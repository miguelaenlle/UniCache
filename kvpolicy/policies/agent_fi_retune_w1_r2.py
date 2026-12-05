"""Output blocks first, then least recently used eviction; admit the waiting
request with the least prompt left to compute first, with aging so that no
request waits much longer than under first come first served."""
from itertools import islice

from kvpolicy.api import Policy as Base

TOK_PER_MS = 4.0  # each ms of waiting counts as this many tokens of prompt


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks, never reused: evict first
        self.idle = {}      # insertion-ordered: oldest idle first
        self.reordered = 0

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
        out = list(islice(self.idle_out, n))
        if len(out) < n:
            out.extend(islice(self.idle, n - len(out)))
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def key(i):
            w = waiting[i]
            left = w.prompt_tokens - w.computed_tokens
            return left - TOK_PER_MS * (now - w.first_seen) - (1e9 if w.preempted else 0)

        res = sorted(range(len(waiting)), key=key)
        if res != list(range(len(waiting))):
            self.reordered += 1
        return res

    def stats(self):
        return {"reordered": self.reordered}
