"""Eviction: generated-token blocks first (never reused), then LRU.
Admission: shortest expected job first with aging. A request's expected output
length is learned online per (prompt-length bucket, follow-up turn or not)."""
import heapq
from itertools import islice
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGING = 0.0          # ms of expected service forgiven per ms waited
DEADLINE = 800000.0  # ms waited after which a request goes first, oldest first
HIT_BONUS = 60000.0  # ms of extra idle life per past reuse of a prompt block
HIT_CAP = 4
MS_PER_OUT = 21.0  # decode time per generated token
MS_PER_IN = 0.15   # rough prefill time per prompt token


def bucket(p, follow):
    b = 0
    while p >= 256 and b < 7:
        p >>= 1
        b += 1
    return (b, follow)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}      # idle prompt block -> stamp of its live heap entry
        self.heap = []
        self.idle_out = {}  # generated-token blocks
        self.out_blocks = defaultdict(int)
        self.key = {}       # request -> bucket
        self.est = {}       # request -> expected service ms
        self.sess_seen = set()
        self.done = set()
        self.preempt_seen = set()
        # learned output blocks per bucket: [sum, count]; prior of 250 blocks
        self.acc = defaultdict(lambda: [250.0 * 4, 4])

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            # LRU, but a block that has been reused stays as if it went idle later
            k = now + HIT_BONUS * min(block.hits, HIT_CAP)
            self.idle[block.id] = block.stamp
            heapq.heappush(self.heap, (k, -block.depth, block.id, block.stamp))
        r = block.request
        if r not in self.done and r in self.key:
            # first block to go idle: the request has ended
            self.done.add(r)
            a = self.acc[self.key[r]]
            a[0] += self.out_blocks.pop(r, 0)
            a[1] += 1

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        heap, idle = self.heap, self.idle
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                v.append(bid)
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        est, key, acc, bs = self.est, self.key, self.acc, self.block_size
        scores = []
        for i, w in enumerate(waiting):
            r = w.request
            k = key.get(r)
            if k is None:
                s = w.session
                follow = s is not None and s in self.sess_seen
                if s is not None:
                    self.sess_seen.add(s)
                k = key[r] = bucket(w.prompt_tokens, follow)
            if w.preempted:
                self.preempt_seen.add(r)
            wait = now - w.first_seen
            if wait > DEADLINE:
                scores.append((w.first_seen - 1e12, i))
                continue
            a = acc[k]
            e = a[0] / a[1] * bs * MS_PER_OUT + w.prompt_tokens * MS_PER_IN
            scores.append((e - AGING * wait, i))
        scores.sort()
        return [i for _, i in scores]

    def stats(self):
        return {"preempted": len(self.preempt_seen), "out_by_bucket": {str(k): round(a[0] / a[1], 1) for k, a in self.acc.items()}}
