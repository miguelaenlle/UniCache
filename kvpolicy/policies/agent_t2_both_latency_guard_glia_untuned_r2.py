"""Eviction tiers, least recently used inside each: (1) generated-token blocks
(never reused), (2) unshared blocks of one-request sessions ("cold"), (3) the rest ("warm").
Admission: requests waiting over 6 s first, in arrival order; then fewest uncached prompt tokens."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_CAP = 6000.0      # ms; requests waiting longer go first, in arrival order


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, oldest first
        self.idle = {}  # warm idle prompt blocks, oldest first
        self.cold = {}  # idle prompt blocks never shared, from one-request sessions
        self.sess = {}  # session -> cached prompt blocks it computed
        self.nreq = {}  # session -> requests seen computing blocks
        self.last_req = {}

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None:
            return
        self.sess[s] = self.sess.get(s, 0) + 1
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.nreq[s] = self.nreq.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        elif block.hits == 0 and self.nreq.get(block.session, 1) < 2:
            # never shared, and its session has sent one request so far
            self.cold[block.id] = now
        else:
            self.idle[block.id] = now

    def on_hit(self, block, now, was_idle):
        self.cold.pop(block.id, None)
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output and block.session is not None:
            c = self.sess.get(block.session, 0) - 1
            if c > 0:
                self.sess[block.session] = c
            else:
                self.sess.pop(block.session, None)
        self.cold.pop(block.id, None)
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) < n:
            v.extend(islice(self.cold, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        sess, bs = self.sess, self.block_size
        old, rest = [], []
        for i, w in enumerate(waiting):
            if now - w.first_seen > AGE_CAP:
                old.append(i)
                continue
            cached = sess.get(w.session, 0) * bs if w.session is not None else 0
            rest.append((max(w.prompt_tokens - cached, 0), i))
        rest.sort()
        return old + [i for _, i in rest]
