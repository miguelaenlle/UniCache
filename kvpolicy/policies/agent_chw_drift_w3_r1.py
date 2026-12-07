"""LRU eviction (vLLM's default) + shortest-prompt-first admission."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # insertion-ordered: oldest idle first

    # ---- cache ----
    def on_idle(self, block, now):
        self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        return list(islice(self.idle, n))

    # ---- queue ----
    def order(self, waiting, running, now):
        # Smallest prompt first; stable sort keeps arrival order among equal lengths.
        return sorted(range(len(waiting)), key=lambda i: waiting[i].prompt_tokens)
