"""Least recently used eviction (output blocks first); shortest prompt first
admission with a wait deadline that protects the tail."""
from itertools import islice

from kvpolicy.api import Policy as Base

DEADLINE_MS = 1_300_000.0  # requests waiting longer than this go first, oldest first


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, never reused: evict first
        self.idle = {}  # insertion-ordered: oldest idle first
        self.overdue = 0

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        cut = now - DEADLINE_MS
        old = []
        rest = []
        for i, w in enumerate(waiting):
            if w.preempted or w.first_seen <= cut:
                old.append(i)
            else:
                rest.append(i)
        if old:
            self.overdue += 1
        rest.sort(key=lambda i: waiting[i].prompt_tokens - waiting[i].computed_tokens)
        return old + rest

    def stats(self):
        return {"overdue_passes": self.overdue}
