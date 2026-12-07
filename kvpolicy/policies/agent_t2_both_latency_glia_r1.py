"""Three-tier LRU eviction, first come first served admission.

Eviction tiers (lowest evicted first, least recently idle first within a tier):
  0  generated-token blocks (never reused)
  1  never-hit prompt blocks of sessions that have sent only one request so far
  2  everything else
"""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = [{}, {}, {}]   # insertion-ordered: oldest idle first
        self.where = {}             # block id -> tier
        self.sess_reqs = {}         # session -> set of request ids seen

    def _remove(self, bid):
        t = self.where.pop(bid, None)
        if t is not None:
            self.tiers[t].pop(bid, None)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None:
            self.sess_reqs.setdefault(block.session, set()).add(block.request)

    def on_idle(self, block, now):
        bid = block.id
        self._remove(bid)
        if block.is_output:
            t = 0
        elif block.hits == 0 and len(self.sess_reqs.get(block.session, ())) <= 1:
            t = 1
        else:
            t = 2
        self.tiers[t][bid] = None
        self.where[bid] = t

    def on_hit(self, block, now, was_idle):
        self._remove(block.id)

    def on_evicted(self, block, now):
        self._remove(block.id)

    def select_victims(self, n, now):
        out = []
        for tier in self.tiers:
            if len(out) >= n:
                break
            out.extend(islice(tier, n - len(out)))
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))   # first come, first served

    def stats(self):
        return {"sessions": len(self.sess_reqs),
                "multi_sessions": sum(1 for r in self.sess_reqs.values() if len(r) > 1)}
