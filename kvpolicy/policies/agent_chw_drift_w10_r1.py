"""Evict generated-token blocks first, then prompt blocks least recently used; admit first come first served."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.outputs = {}  # insertion-ordered: oldest idle first
        self.prompts = {}

    # ---- cache ----
    def on_idle(self, block, now):
        (self.outputs if block.is_output else self.prompts)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.outputs.pop(block.id, None)
        self.prompts.pop(block.id, None)

    def on_evicted(self, block, now):
        self.outputs.pop(block.id, None)
        self.prompts.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.outputs, n))
        if len(victims) < n:
            victims += islice(self.prompts, n - len(victims))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
