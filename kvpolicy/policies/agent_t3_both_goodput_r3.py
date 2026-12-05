"""Joint policy: output-first then LRU eviction; deadline-aware admission.

Admission: requests that can still make the 2 s TTFT target go first, in
arrival order; requests already past it are held back (they run only when
the server would otherwise idle), so they stop delaying the ones that can
still make it."""
from itertools import islice

from kvpolicy.api import Policy as Base

DEADLINE_MS = 1850.0
PER_TOKEN_MS = 0.15


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, oldest first
        self.idle = {}  # idle prompt blocks, oldest first
        self.held = 0
        self.preempted = 0

    # ---- cache ----
    def on_idle(self, block, now):
        (self.out if block.is_output else self.idle)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        live = [i for i, w in enumerate(waiting)
                if w.preempted
                or now - w.first_seen < DEADLINE_MS - PER_TOKEN_MS * w.prompt_tokens]
        self.preempted += sum(1 for w in waiting if w.preempted)
        self.held += len(waiting) - len(live)
        return live

    def stats(self):
        return {"held": self.held, "preempted_seen": self.preempted}
