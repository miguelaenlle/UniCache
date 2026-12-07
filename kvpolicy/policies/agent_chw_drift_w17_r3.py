"""LRU eviction; first come first served admission (vLLM's default behaviour).

Eviction: idle blocks in the order they went idle, oldest first.
Admission: arrival order (the queue is at most 2 deep on this traffic).
"""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # insertion-ordered: oldest idle first

    def on_idle(self, block, now):
        self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        return list(islice(self.idle, n))

    def order(self, waiting, running, now):
        return list(range(len(waiting)))
