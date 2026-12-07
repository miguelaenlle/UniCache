"""Eviction: generated-token blocks first, then prompt blocks least recently used.
Admission: first come, first served."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}     # idle generated-token blocks, oldest idle first
        self.idle = {}    # idle prompt blocks, oldest idle first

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
        victims = list(islice(self.out, n))
        if len(victims) < n:
            victims += islice(self.idle, n - len(victims))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
