"""Tiered eviction: drop the blocks least likely to be reused first.

  0  generated-token blocks (never reused)                       LRU
  1  never-hit prompt blocks of short requests (< 512 tokens)    LRU
  2  everything else, by a key fixed when the block turns idle:
       idle time (s) + W * log2(1 + hits)
     so a block that has been reused often survives longer, while an old
     block still ages out. Smallest key goes first.
"""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

SHORT_BLOCKS = 32  # request prompt shorter than 512 tokens
W = 10.0  # seconds of extra life per doubling of hits


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.lru = ({}, {})  # tiers 0 and 1, insertion-ordered: oldest idle first
        self.heap = []  # tier 2: (key, seq, id, stamp)
        self.live = {}  # tier-2 id -> stamp of its live heap entry
        self.where = {}  # id -> tier
        self.seq = 0
        self.req_len = {}  # request -> max prompt depth seen
        self.c = Counter()

    def on_cached(self, block, now):
        if not block.is_output:
            r = block.request
            if block.depth >= self.req_len.get(r, -1):
                self.req_len[r] = block.depth

    def tier(self, block):
        if block.is_output:
            return 0
        if block.hits == 0 and self.req_len.get(block.request, 0) < SHORT_BLOCKS:
            return 1
        return 2

    def on_idle(self, block, now):
        t = self.tier(block)
        self.where[block.id] = t
        if t < 2:
            self.lru[t][block.id] = None
            return
        self.seq += 1
        self.live[block.id] = block.stamp
        key = now / 1000.0 + W * math.log2(1 + block.hits)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def _drop(self, bid):
        t = self.where.pop(bid, None)
        if t is None:
            return
        if t < 2:
            self.lru[t].pop(bid, None)
        else:
            self.live.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)
        self.c["ev%d" % self.tier(block)] += 1

    def select_victims(self, n, now):
        out = []
        for t in self.lru:
            for bid in t:
                out.append(bid)
                if len(out) >= n:
                    return out
        heap, live = self.heap, self.live
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                out.append(bid)
        return out

    def stats(self):
        return dict(self.c)
