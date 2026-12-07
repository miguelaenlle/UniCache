"""Eviction: idle generated-token blocks first (they are never reused), then
least recently used idle prompt blocks. Admission: first come, first served."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, oldest first
        self.idle = {}  # idle prompt blocks, oldest first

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
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
