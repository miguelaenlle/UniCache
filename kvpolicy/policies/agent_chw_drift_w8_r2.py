"""Eviction: idle blocks by idle time, kept longer the more hits they had (including earlier lives of the
same hash), tail first within a request; admission = queue order (FCFS)."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_MS = 40000.0  # ms of extra life per doubling of a block's hit count (earlier lives included)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []   # (key, -depth, id, stamp) of idle blocks
        self.idle = {}   # id -> stamp of the live heap entry
        self.prior = {}  # hash of evicted prompt block -> hits it had (incl. earlier lives)
        self.extra = {}  # id of recomputed prompt block -> hits of its earlier lives

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output:
            p = self.prior.pop(block.hash, None)
            if p:
                self.extra[block.id] = p

    def on_idle(self, block, now):
        self.idle[block.id] = block.stamp
        hits = block.hits + self.extra.get(block.id, 0)
        key = now + HIT_MS * math.log2(1 + hits)
        heapq.heappush(self.heap, (key, -block.depth, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.prior[block.hash] = block.hits + self.extra.pop(block.id, 0)

    def select_victims(self, n, now):
        victims = []
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
