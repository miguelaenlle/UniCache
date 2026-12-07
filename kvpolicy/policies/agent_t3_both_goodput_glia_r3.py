"""Eviction: generated-token blocks first (never reused), then LRU.
Admission: requests that can still meet the 2 s first-token target go first
(oldest first), already-late ones after."""
from itertools import islice

from kvpolicy.api import Policy as Base

SLACK_MS = 1800.0  # 2 s TTFT target minus ~200 ms to compute the prompt once admitted


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # insertion-ordered: oldest idle first
        self.idle = {}

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        if len(victims) < n:
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        fresh, late = [], []
        for i, w in enumerate(waiting):
            if now - w.first_seen < SLACK_MS:
                fresh.append(i)
            else:
                late.append(i)
        return fresh + late
