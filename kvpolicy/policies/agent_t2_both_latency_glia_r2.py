"""Tiered LRU eviction; first come first served admission.

Tiers, evicted in order, LRU within each, fixed when a block turns idle:
  0   generated-token blocks (never reused)
  1   never-hit prompt blocks of sessions seen with only one request
  2+  other prompt blocks, bucketed by how many requests their session has had so far:
      sessions with fewer requests are evicted first."""
from bisect import bisect_left
from itertools import islice

from kvpolicy.api import Policy as Base

# other prompt blocks of sessions seen with <= EDGES[i] requests go to tier 2+i
EDGES = (2, 3, 5, 10)  # sub 26: (2, 4, 8, 16, 32) costs +1.4%


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = tuple({} for _ in range(3 + len(EDGES)))  # each insertion-ordered: oldest idle first
        self.where = {}  # block id -> tier index
        self.sess_last = {}  # session -> last request that cached a block
        self.sess_n = {}  # session -> number of requests seen caching blocks

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_n[s] = self.sess_n.get(s, 0) + 1

    def on_idle(self, block, now):
        n = self.sess_n.get(block.session, 1)
        if block.is_output:
            t = 0
        elif block.hits == 0 and n <= 1:
            t = 1
        else:
            t = 2 + bisect_left(EDGES, n)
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
            if len(out) >= n:
                break
            out.extend(islice(tier, n - len(out)))
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
