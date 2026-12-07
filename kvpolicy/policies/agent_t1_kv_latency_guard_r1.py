"""Tiered, session-aware LRU.

Idle blocks are ranked once, when they turn idle, and the smallest key is
evicted first:
  tier 0  generated-token blocks (never reused here)
  tier 1  prompt blocks of sessions seen only once and never hit
  tier 2  everything else, ordered by idle time minus BETA times the
          session's typical gap between turns: sessions that come back
          quickly are kept, slow ones age faster.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

BETA = 0.5
EWMA = 0.3
TIER = 1e12


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_req = {}  # session -> latest request id
        self.sess_n = defaultdict(int)
        self.sess_end = {}
        self.sess_gap = {}
        self.global_gap = 15000.0
        self.hits_by_tier = [0, 0, 0]

    def on_cached(self, block, now):
        s = block.session
        if s is None or self.sess_req.get(s) == block.request:
            return
        self.sess_req[s] = block.request
        self.sess_n[s] += 1
        end = self.sess_end.get(s)
        if end is not None:
            g = now - end
            self.global_gap += 0.01 * (g - self.global_gap)
            old = self.sess_gap.get(s)
            self.sess_gap[s] = g if old is None else old + EWMA * (g - old)

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        s = block.session
        if block.hits == 0 and (s is None or self.sess_n[s] <= 1):
            return (1, now)
        gap = self.sess_gap.get(s, self.global_gap) if s is not None else self.global_gap
        return (2, now - BETA * gap)

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_end[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = self.key(block, now)
        heapq.heappush(self.heap, (k[0] * TIER + k[1], self.seq, block.id, block.stamp, k[0]))

    def on_hit(self, block, now, was_idle):
        if self.idle.pop(block.id, None) is not None:
            pass

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp, _ = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"global_gap": round(self.global_gap)}
