"""Tiered eviction keyed on what predicts reuse in this traffic.

Measured with stats(): a prompt block that has never been hit is rarely hit
while still cached (~2%), while blocks that have been hit keep getting hit
(hot shared prefixes: a few apps' system prompts). Blocks of sessions already
known to be multi-turn come back more often. How often a fresh block gets
reused also depends on the app (the shared prefix the session's first request
hangs from); that rate is learned online.
Eviction order (LRU, tail first, within each tier unless noted):
  0. generated-token blocks (never reused)
  1. never-hit prompt blocks from apps with little reuse
  2. other never-hit prompt blocks
  3. never-hit blocks of multi-turn sessions or apps with much reuse
  4. blocks hit once or twice
  5. blocks hit three times or more, deepest first (a prefix's tail costs
     one block to recompute, its head costs all of it)
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = [{}, {}, {}, {}, {}]
        self.where = {}               # block id -> tier index
        self.hot_hits = params.get("hot_hits", 5)
        self.hot = []                 # (-depth, seq, id, stamp)
        self.hot_live = {}            # id -> stamp of its live heap entry
        self.seq = 0
        self.low_app = params.get("low_app", 0.5)
        self.high_app = params.get("high_app", 2.0)
        self.last_req = {}            # session -> last request seen
        self.nreq = Counter()         # session -> requests seen
        self.last_hit = None          # usually the parent of the next computed block
        self.app = {}                 # session -> shared prefix of its first request
        self.app_idle = Counter()     # app -> fresh blocks gone idle
        self.app_reuse = Counter()    # app -> of those, later hit
        self.tot_idle = 0
        self.tot_reuse = 0
        self.picked = Counter()

    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None or self.last_req.get(s) == block.request:
            return
        self.last_req[s] = block.request
        self.nreq[s] += 1
        if s not in self.app:
            lh = self.last_hit
            self.app[s] = lh.hash if lh is not None and lh.depth == block.depth - 1 else None

    def _app_reuse(self, s):
        """This session's app's fresh-block reuse rate relative to overall."""
        a = self.app.get(s)
        overall = (self.tot_reuse + 1) / (self.tot_idle + 1)
        rate = (self.app_reuse[a] + overall * 1000) / (self.app_idle[a] + 1000)
        return rate / overall

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output:
            t = 0
        elif 0 < block.hits < self.hot_hits:
            t = 4
        elif block.hits > 0:
            self.seq += 1
            self.hot_live[bid] = block.stamp
            heapq.heappush(self.hot, (-block.depth, self.seq, bid, block.stamp))
            if len(self.hot) > 4 * len(self.hot_live) + 1024:
                # drop stale entries so the heap stays proportional to live ones
                live = self.hot_live
                self.hot = [e for e in self.hot if live.get(e[2]) == e[3]]
                heapq.heapify(self.hot)
            return
        else:
            s = block.session
            if block.stamp == 1:
                self.app_idle[self.app.get(s)] += 1
                self.tot_idle += 1
            rel = self._app_reuse(s)
            if rel >= self.high_app or (s is not None and self.nreq[s] >= 2):
                t = 3
            elif rel < self.low_app:
                t = 1
            else:
                t = 2
        self.tiers[t][bid] = None
        self.where[bid] = t

    def _drop(self, bid):
        t = self.where.pop(bid, None)
        if t is not None:
            self.tiers[t].pop(bid, None)
        self.hot_live.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self.last_hit = block
        if block.hits == 1 and not block.is_output:
            self.app_reuse[self.app.get(block.session)] += 1
            self.tot_reuse += 1
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        v = []
        for t, tier in enumerate(self.tiers):
            if len(v) >= n:
                return v
            for bid in tier:
                if len(v) >= n:
                    return v
                v.append(bid)
                self.picked[str(t)] += 1
        heap, live = self.hot, self.hot_live
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                v.append(bid)
                self.picked["5"] += 1
        return v

    def stats(self):
        return {"picked_by_tier": dict(self.picked),
                "tier_sizes": [len(t) for t in self.tiers] + [len(self.hot_live)],
                "app_reuse": [[c, self.app_reuse[a]] for a, c in self.app_idle.most_common(5)]}
