"""Output-first LRU eviction + shortest-uncached-first admission with an aging bound.

Eviction: generated-token blocks first (never reused), then never-hit prompt blocks of
one-request sessions, then other prompt blocks; LRU within each tier.
Admission: key = arrival + MS_PER_TOKEN * uncached tokens; requests waiting longer
than AGE_MS go first, in arrival order.
"""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    MS_PER_TOKEN = 20.0
    AGE_MS = 48000.0

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # generated blocks, oldest idle first
        self.cold = {}         # never-hit prompt blocks of one-request sessions
        self.idle = {}         # other prompt blocks, oldest idle first
        self.sess_cached = {}  # session -> cached prompt blocks
        self.sess_last = {}    # session -> last request seen
        self.multi = set()     # sessions that have had more than one request

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_cached[s] = self.sess_cached.get(s, 0) + 1
            last = self.sess_last.get(s)
            if last is not None and last != block.request:
                self.multi.add(s)
            self.sess_last[s] = block.request

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        elif block.hits == 0 and block.session not in self.multi:
            self.cold[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.out_idle.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out_idle.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_cached.get(s, 0) - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                self.sess_cached.pop(s, None)

    def select_victims(self, n, now):
        victims = list(islice(self.out_idle, n))
        if len(victims) < n:
            victims.extend(islice(self.cold, n - len(victims)))
        if len(victims) < n:
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        sc, bs = self.sess_cached, self.block_size
        keys = []
        for i, w in enumerate(waiting):
            if now - w.first_seen > self.AGE_MS:
                keys.append((0, w.first_seen, i))  # waited too long: arrival order, first
                continue
            cached = sc.get(w.session, 0) * bs if w.session is not None else 0
            unc = max(w.prompt_tokens - cached, 0)
            keys.append((1, w.first_seen + self.MS_PER_TOKEN * unc, i))
        keys.sort()
        return [k[2] for k in keys]
