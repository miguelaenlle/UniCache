"""Joint policy.

Eviction: generated-token blocks first (never reused), then least recently used.
Admission: requests that can still meet the 2 s TTFT target go first, in arrival
order; requests that have already waited past the cutoff go after them (still
in arrival order), since they count as misses whatever we do."""
from itertools import islice

from kvpolicy.api import Policy as Base

CUTOFF_MS = 1800.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # output blocks, oldest idle first
        self.idle = {}      # prompt blocks, oldest idle first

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
        fresh = [i for i, w in enumerate(waiting) if now - w.first_seen < CUTOFF_MS]
        late = [i for i, w in enumerate(waiting) if now - w.first_seen >= CUTOFF_MS]
        return fresh + late
