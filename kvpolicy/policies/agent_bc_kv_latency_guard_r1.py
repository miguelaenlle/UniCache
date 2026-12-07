"""LRU with a time bonus: a block's key is the time it turned idle plus a
bonus for evidence that it will be reused. Output blocks go first."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_BONUS = 15000.0 # ms added per past hit (capped)
HIT_CAP = 3
GHOST_BONUS = 40000.0  # ms added if this prefix was evicted before and came back
GHOST2_BONUS = 60000.0  # same, for a prefix that came back 2+ times
GHOST3_BONUS = 120000.0  # 3+ times: about 80% of these come back again
DEPTH_COST = 0.0  # ms taken off per block of depth: tails go first
GHOST_MAX = 400000 # remembered evicted hashes


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.ghost = {}  # hash -> (times it came back after eviction, class)
        self.reused = {}  # block id -> times its prefix came back
        self.c = Counter()

    def key(self, block, now):
        if block.is_output:
            return -1.0
        k = now + HIT_BONUS * min(block.hits, HIT_CAP) - DEPTH_COST * block.depth
        g = self.reused.get(block.id)
        if g:
            k += GHOST_BONUS if g < 2 else GHOST2_BONUS if g < 3 else GHOST3_BONUS
        return k

    def on_cached(self, block, now):
        if block.is_output:
            return
        e = self.ghost.pop(block.hash, None)
        if e is not None:
            self.reused[block.id] = e[0]
            self.c["rc_" + e[1]] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle:
            self.c["hit_h%d_g%d" % (min(block.hits - 1, 3),
                                    min(self.reused.get(block.id, 0), 3))] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        g = self.reused.pop(block.id, 0)
        if not block.is_output:
            cls = "h%d_g%d" % (min(block.hits, 3), min(g, 3))
            self.c["ev_" + cls] += 1
            ghost = self.ghost
            ghost[block.hash] = (g + 1, cls)
            if len(ghost) > GHOST_MAX:
                del ghost[next(iter(ghost))]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return dict(sorted(self.c.items()))
