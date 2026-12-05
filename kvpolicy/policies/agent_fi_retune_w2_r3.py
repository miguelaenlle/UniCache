"""Output blocks first (never reused), then least recently used prompt blocks;
admit waiting requests shortest prompt first, with an age guard."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, oldest first
        self.idle = {}  # idle prompt blocks, oldest first

    # ---- cache ----
    def on_idle(self, block, now):
        (self.out if block.is_output else self.idle)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def key(i):
            w = waiting[i]
            return (not w.preempted, now - w.first_seen < 1500,
                    w.prompt_tokens - w.computed_tokens)
        return sorted(range(len(waiting)), key=key)
