"""Eviction in two tiers, each least recently used: blocks never hit, then
blocks hit at least once. Admission by arrival time plus a handicap
proportional to prompt length (shortest-first with aging)."""
from itertools import islice

from kvpolicy.api import Policy as Base

TOKEN_MS = 0.3   # ms of queue priority given up per prompt token


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {})  # id -> idle time; insertion-ordered, oldest first

    # ---- cache ----
    def on_idle(self, block, now):
        self.tiers[1 if block.hits else 0][block.id] = now

    def _drop(self, bid):
        for d in self.tiers:
            if d.pop(bid, None) is not None:
                return

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        out = list(islice(self.tiers[0], n))
        if len(out) < n:
            out += islice(self.tiers[1], n - len(out))
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        keys = [w.first_seen + TOKEN_MS * w.prompt_tokens for w in waiting]
        return sorted(range(len(waiting)), key=lambda i: keys[i])
