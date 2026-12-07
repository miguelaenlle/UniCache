"""Eviction: generated-token blocks first (never reused), then least recently
used prompt blocks.
Admission: shortest predicted output first, with aging; output is predicted
from the prompt-length bucket and, for a follow-up turn, mostly from its
session's previous turn."""
from collections import Counter, defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

BW = 128  # prompt bucket width (tokens)
PRIOR = 14.0  # output blocks predicted for an empty bucket (~mean output), weight 5
W_PREV = 0.75  # weight of the previous turn's output in a follow-up's prediction
AGE = 1 / 1000.0  # output blocks of priority per ms waited (~one block's decode time)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}  # output blocks, insertion-ordered: oldest idle first
        self.idle = {}  # prompt blocks, insertion-ordered: oldest idle first
        self.outb = Counter()  # request -> output blocks cached
        self.plen = {}  # request -> prompt tokens
        self.sess_reqs = defaultdict(list)  # session -> its requests, in order
        self.done = set()  # finished requests
        self.bsum = Counter()  # prompt bucket -> output blocks of finished requests
        self.bcnt = Counter()

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.outb[block.request] += 1

    def on_idle(self, block, now):
        if not block.is_output:
            self.idle[block.id] = None
            return
        self.out_idle[block.id] = None
        r = block.request
        if r not in self.done:  # first output block idle: the request finished
            self.done.add(r)
            k = self.plen.get(r, 0) // BW
            self.bsum[k] += self.outb[r]
            self.bcnt[k] += 1

    def _drop(self, block):
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)

    def select_victims(self, n, now):
        v = list(islice(self.out_idle, n))
        return v + list(islice(self.idle, n - len(v)))

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.plen:
                self.plen[w.request] = w.prompt_tokens
                self.sess_reqs[w.session].append(w.request)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        # shortest predicted output first; prediction = mean output of finished
        # requests in the same prompt-length bucket, and for a follow-up mostly
        # its previous turn's output; waiting earns AGE blocks per ms
        bs, bn = self.bsum, self.bcnt
        keys = []
        for w in waiting:
            k = w.prompt_tokens // BW
            p = (bs[k] + PRIOR * 5) / (bn[k] + 5)
            reqs = self.sess_reqs[w.session]
            if len(reqs) > 1 and reqs[-1] == w.request:  # follow-up turn
                p = W_PREV * self.outb[reqs[-2]] + (1 - W_PREV) * p
            keys.append(p - AGE * (now - w.first_seen))
        return sorted(range(len(waiting)), key=lambda i: keys[i])
