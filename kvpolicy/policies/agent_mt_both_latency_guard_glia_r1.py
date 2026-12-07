"""Two-tier LRU eviction, shortest-prompt-first admission with one aged slot.

Idle blocks are evicted in this order: blocks never hit (including generated
tokens), then blocks hit at least once (shared prefixes). Within a tier, the
block idle longest goes first."""
from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE = 12000.0

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {})  # insertion-ordered: never hit, hit
        self.where = {}  # id -> tier index

    # ---- cache ----
    def on_idle(self, block, now):
        t = 1 if block.hits else 0
        self.tiers[t][block.id] = None
        self.where[block.id] = t

    def _drop(self, bid):
        t = self.where.pop(bid, None)
        if t is not None:
            self.tiers[t].pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        out = []
        for tier in self.tiers:
            for bid in tier:
                out.append(bid)
                if len(out) == n:
                    return out
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        # Of the requests waiting longer than AGE ms only the oldest goes first,
        # so at most one long prompt holds admission back. The rest go shortest
        # remaining prompt first.
        oldest = None
        for i, w in enumerate(waiting):
            if now - w.first_seen > self.AGE and (
                    oldest is None or w.first_seen < waiting[oldest].first_seen):
                oldest = i

        def key(i):
            if i == oldest:
                return (-1, 0)
            w = waiting[i]
            return ((w.prompt_tokens - w.computed_tokens) // 16, -i)
        return sorted(range(len(waiting)), key=key)
