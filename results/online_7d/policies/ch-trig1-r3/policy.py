"""Output-blocks-first LRU eviction; shortest-prompt-first admission with an age cap.

Generated-token blocks are never reused, so they are evicted before any prompt
block; within each kind, the block idle longest goes first.
Requests that have waited longer than AGE_MS go first, oldest first, so the
longest waits do not grow; the rest are ordered by prompt length (short first)."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 510_000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}  # idle output block ids, oldest idle first
        self.prompt = {}  # idle prompt block ids, oldest idle first

    # ---- cache ----
    def on_idle(self, block, now):
        d = self.out if block.is_output else self.prompt
        d.pop(block.id, None)
        d[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.prompt.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.prompt.pop(block.id, None)
        self.out.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        v += islice(self.prompt, n - len(v))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        old, rest = [], []
        for i, w in enumerate(waiting):
            if now - w.first_seen > AGE_MS:
                old.append(i)
            else:
                rest.append(i)
        rest.sort(key=lambda i: waiting[i].prompt_tokens)
        return old + rest
