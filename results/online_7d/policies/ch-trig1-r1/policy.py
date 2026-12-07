"""Output-first LRU eviction; shortest-prompt-first admission with a 480 s age cutoff.

Idle blocks holding generated tokens (never reused) are evicted first, then
idle prompt blocks, least recently used first. Requests that have waited
longer than AGE_MS go first, oldest first, so the tail is bounded; the rest
are ordered by prompt length, shortest first."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 480_000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        # idle blocks, insertion-ordered (oldest idle first), in eviction tiers:
        self.out = {}  # generated tokens: never reused
        self.idle = {}  # prompt blocks

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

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
        keys = []
        for i, w in enumerate(waiting):
            if now - w.first_seen > AGE_MS:
                keys.append((0, w.first_seen, i))
            else:
                keys.append((1, w.prompt_tokens, i))
        keys.sort()
        return [k[2] for k in keys]
