"""Recency plus remembered frequency. Each prompt-block hash remembers how
often it has been used (cached or hit), even after eviction. An idle block's
key is the time it turned idle plus a bonus per extra use; smallest key goes
first. Output blocks are never reused and always go first."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

BONUS_MS = 60000.0
MAXC = 8


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.out = {}
        self.seen = {}  # hash -> use count, survives eviction
        self.seq = 0
        self.evict_c = Counter()

    def on_cached(self, block, now):
        if not block.is_output:
            self.seen[block.hash] = self.seen.get(block.hash, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        c = min(self.seen.get(block.hash, 1), MAXC)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (now + BONUS_MS * (c - 1), self.seq, block.id, block.stamp, c))

    def on_hit(self, block, now, was_idle):
        self.seen[block.hash] = self.seen.get(block.hash, 0) + 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        out = self.out
        while out and len(victims) < n:
            bid = next(iter(out))
            del out[bid]
            victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp, c = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.evict_c[c] += 1
        return victims

    def stats(self):
        return {"evict_count": dict(sorted(self.evict_c.items())),
                "seen": len(self.seen)}
