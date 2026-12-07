"""Tiered eviction: output blocks, then never-reused blocks of short prompts,
then everything else by LRU (with a bonus for blocks that were reused)."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

SHORT_BLOCKS = 32      # prompts under 512 tokens are rarely reused
HIT_BONUS_MS = 15000.0  # extra idle-time credit per past hit


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.req_len = {}          # request -> deepest prompt block seen + 1
        self.tier_ev = Counter()

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        if block.hits == 0 and self.req_len.get(block.request, 0) <= SHORT_BLOCKS:
            return (1, now)
        return (2, now + HIT_BONUS_MS * min(block.hits, 8))

    def on_cached(self, block, now):
        if not block.is_output:
            d = block.depth + 1
            if d > self.req_len.get(block.request, 0):
                self.req_len[block.request] = d

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = self.key(block, now)
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.tier_ev[k[0]] += 1
        return victims

    def stats(self):
        return {"tier_evictions": dict(self.tier_ev)}
