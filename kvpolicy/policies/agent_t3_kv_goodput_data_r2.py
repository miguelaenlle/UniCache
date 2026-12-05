"""Aged-priority eviction.

Each idle block gets a key fixed when it turns idle: idle_since plus a bonus
that reflects how valuable it is to keep. The smallest key is evicted.
  - generated-token blocks are never reused: evicted first
  - blocks already hit (shared prefixes) get a bonus
  - blocks released by a long prompt get a bonus proportional to that
    prompt's length: recomputing it costs more. The whole released chain gets
    the same bonus, so a prompt is still trimmed from its tail.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.HIT_BONUS = params.get("hit_bonus", 90000.0)
        self.LEN_MS = params.get("len_ms", 300.0)  # bonus per block of prompt length
        self.chain_now = None
        self.chain_depth = -1
        self.chain_len = 0

    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        # A request's blocks turn idle together, tail first: a new chain starts
        # when the clock moves or the depth stops decreasing.
        if now != self.chain_now or block.depth >= self.chain_depth:
            self.chain_len = block.depth + 1
        self.chain_now = now
        self.chain_depth = block.depth
        k = now - block.depth * 1e-3 + self.LEN_MS * self.chain_len
        if block.hits > 0:
            k += self.HIT_BONUS
        return k

    def on_idle(self, block, now):
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims
