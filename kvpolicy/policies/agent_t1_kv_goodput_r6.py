"""LRU with class offsets and a depth penalty.

A block's eviction key, fixed when it turns idle, is
    idle time - class offset - DEPTH_MS * depth
and the smallest key goes first. Classes:
  generated-token blocks (never reused)                        offset inf
  never-hit prompt blocks of one-request sessions              offset big
  blocks of sessions whose latest prompt is short              offset SHORT_OFF
  everything else                                              offset 0
The depth penalty trims the deep tails of many sessions before the heads of
old ones: misses get spread as small partial recomputes instead of whole
prompts, which keeps more requests under the TTFT target.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.SHORT = params.get("SHORT", 128)
        self.SHORT_OFF = params.get("SHORT_OFF", 10000.0)
        self.LONG = params.get("LONG", 60000.0)
        self.LONG_OFF = params.get("LONG_OFF", 15000.0)
        self.end_t = {}
        self.gap = {}
        self.heap = []
        self.idle = {}               # id -> stamp of the live heap entry
        self.seq = 0
        self.last_req = {}
        self.nreq = defaultdict(int)
        self.reqlen = {}             # session -> blocks in its latest request

    def on_cached(self, block, now):
        r = block.request
        s = block.session
        if self.last_req.get(s) != r:
            self.last_req[s] = r
            self.nreq[s] += 1
            self.reqlen[s] = 0
            e = self.end_t.get(s)
            if e is not None:
                self.gap[s] = now - e
        if block.depth >= self.reqlen[s]:
            self.reqlen[s] = block.depth + 1

    def on_idle(self, block, now):
        s = block.session
        if block.is_output:
            key = now - 1e15
        elif block.hits == 0 and self.nreq.get(s, 1) <= 1:
            key = now - 1e12
        else:
            key = now
            if self.reqlen.get(s, 0) <= self.SHORT:
                key -= self.SHORT_OFF
            if self.gap.get(s, 0) > self.LONG:
                key -= self.LONG_OFF
        if s is not None and not block.is_output:
            self.end_t[s] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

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
