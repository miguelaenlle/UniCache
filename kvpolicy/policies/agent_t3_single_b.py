"""LRU with offsets, ranked once when a block turns idle.

Generated-token blocks go first (never reused). Prompt blocks leave in order
of an effective idle time:
  idle time + BONUS_MS if the block has already been reused
            - DEPTH_MS * depth (deep tails of long prompts go before heads)
"""
import heapq
from collections import Counter, OrderedDict

from kvpolicy.api import Policy as Base

BONUS_MS = 20_000
LEN_MS = 300
HIT_CAP = 3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = OrderedDict()
        self.heap = []
        self.idle = {}  # bid -> stamp of live heap entry
        self.c = Counter()
        self.rlen = OrderedDict()  # request -> prompt blocks it computed (deepest + 1)
        self.ghost = OrderedDict()  # hashes of evicted prompt blocks
        self.hot = OrderedDict()    # hashes recomputed after eviction
        self.ghost_cap = 4 * capacity_blocks

    def on_cached(self, block, now):
        if not block.is_output:
            if self.ghost.pop(block.hash, False) is None:
                self.hot[block.hash] = None
                if len(self.hot) > self.ghost_cap:
                    self.hot.popitem(last=False)
            r = self.rlen
            if block.depth >= r.get(block.request, -1):
                r[block.request] = block.depth + 1
                r.move_to_end(block.request)
                if len(r) > 4096:
                    r.popitem(last=False)

    def key(self, block, now):
        k = now + LEN_MS * self.rlen.get(block.request, 0)
        k += BONUS_MS * min(block.hits + (block.hash in self.hot), HIT_CAP)
        return k

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.ghost[block.hash] = None
            if len(self.ghost) > self.ghost_cap:
                self.ghost.popitem(last=False)

    def select_victims(self, n, now):
        v = []
        for bid in self.out:
            if len(v) >= n:
                return v
            v.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(v) < n:
            _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                v.append(bid)
        return v

    def stats(self):
        return dict(self.c, idle=len(self.idle), heap=len(self.heap))
