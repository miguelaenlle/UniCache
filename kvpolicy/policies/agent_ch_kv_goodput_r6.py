"""Frequency-aged LRU.

Output blocks are never reused, so they go first. Prompt blocks are ranked by
the time they turned idle plus a bonus that grows with how often the block
has been reused: in this traffic a block that was hit once is several times
more likely to be needed again than one that never was.
"""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

BONUS_MS = 30000.0
LONG_BLOCKS = 128
SHORT_PENALTY_MS = 600000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.c = Counter()
        self.plen = {}  # request -> prompt length in blocks

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + BONUS_MS * math.log2(1 + block.hits)
        if self.plen.get(block.request, 0) < LONG_BLOCKS:
            k -= SHORT_PENALTY_MS
        return k

    def on_cached(self, block, now):
        if not block.is_output:
            r = block.request
            if block.depth + 1 > self.plen.get(r, 0):
                self.plen[r] = block.depth + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return dict(self.c)
