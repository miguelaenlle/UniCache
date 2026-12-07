"""LRU eviction + shortest-prompt-first admission with an age cap.

Eviction: least recently idle block first.
Admission: requests waiting longer than CAP_MS first, then the rest; smallest
prompt first within each group."""
from itertools import islice

from kvpolicy.api import Policy as Base

CAP_MS = 850_000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}             # insertion-ordered: oldest idle first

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
        return sorted(range(len(waiting)), key=lambda i: (
            now - waiting[i].first_seen <= CAP_MS, waiting[i].prompt_tokens))
