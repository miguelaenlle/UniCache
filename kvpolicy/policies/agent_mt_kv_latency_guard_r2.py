"""Frequency-aware eviction for prefix-shared traffic.

1. Generated-token blocks (never reused) and deep prompt blocks that were never
   reused go first, oldest idle first. Reuse here is almost all in the first D
   blocks of a prompt (shared system prompts / documents).
2. Everything else is ranked GDSF-style: key = L + W * log2(1 + hits), where L
   rises to the key of each evicted block, so blocks that were popular long ago
   eventually age out. Ties go to the deeper block (a chain's tail first).

All operations are O(log n) per block; nothing scans the cache.
"""
import heapq
import math
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.first = {}  # insertion-ordered: oldest idle first
        self.heap = []
        self.idle = {}   # id -> stamp of the live heap entry
        self.L = 0.0
        self.W = float(params.get("W", 1.0))
        self.H = float(params.get("H", 120000.0))  # ms
        self.D = int(params.get("D", 384))
        self.seq = 0

    def on_idle(self, block, now):
        if block.is_output or (block.hits == 0 and block.depth >= self.D):
            self.first[block.id] = None
            return
        self.seq += 1
        age = now - block.cached_at
        k = self.L + self.W * math.log2(1 + block.hits * self.H / (age + self.H))
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (k, -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.first.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.first.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.first, n))
        heap, idle = self.heap, self.idle
        while heap and len(v) < n:
            k, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                self.L = k
                v.append(bid)
        return v

    def stats(self):
        return {"L": round(self.L, 2), "heap": len(self.heap),
                "idle": len(self.idle), "first": len(self.first)}
