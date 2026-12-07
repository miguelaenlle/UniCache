"""Eviction: generated-token blocks first, then least recently used.
Admission: requests that can still meet the 2 s first-token target go first
(oldest first); requests already past it are held back, so they stop taking
slots from requests that can still make it."""
from itertools import islice

from kvpolicy.api import Policy as Base

# A request still waiting after this long is unlikely to get its first token
# within 2 s (prefill and the passes before it), so it is held back.
CUTOFF_MS = 1700.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}      # insertion-ordered: oldest idle first
        self.idle_out = {}  # output blocks (never reused), evicted before any prompt block

    # ---- cache ----
    def on_idle(self, block, now):
        (self.idle_out if block.is_output else self.idle)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        cut = now - CUTOFF_MS
        return [i for i, w in enumerate(waiting) if w.first_seen > cut]
