"""Eviction: generated-token blocks first (never reused), then no-hit prompt blocks of
sessions seen with only one request, then other no-hit prompt blocks, then prompt
blocks that have been hit; LRU within each. Admission: preempted requests first,
then shortest remaining prompt, aged by waiting time so long prompts are not starved."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.5


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # insertion-ordered: oldest idle first
        # idle prompt blocks: [one request seen in the session, no hits],
        # [more requests seen, no hits], [hits > 0]; each LRU, first evicted first
        self.prompt_tiers = [{}, {}, {}]
        self.tier_of = {}
        self.turns = {}  # session -> [latest request, requests seen]

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            t = self.turns.get(s)
            if t is None:
                self.turns[s] = [block.request, 1]
            elif t[0] != block.request:
                t[0] = block.request
                t[1] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            t = 1 if block.session is None else self.turns.get(block.session, (0, 1))[1]
            tier = 2 if block.hits else (1 if t > 1 else 0)
            self.tier_of[block.id] = tier
            self.prompt_tiers[tier][block.id] = None

    def _drop(self, bid):
        self.idle_out.pop(bid, None)
        tier = self.tier_of.pop(bid, None)
        if tier is not None:
            self.prompt_tiers[tier].pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        for d in self.prompt_tiers:
            if len(v) >= n:
                break
            v.extend(islice(d, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        def key(i):
            w = waiting[i]
            if w.preempted:
                return (0, w.first_seen)
            return (1, w.prompt_tokens - AGE_TOKENS_PER_MS * (now - w.first_seen))

        return sorted(range(len(waiting)), key=key)
