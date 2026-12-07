"""Tiered eviction.

1. Generated-token blocks (never reused), oldest idle first.
2. Cold prompt blocks: never hit, content never computed before, and the
   session has sent only one request (most such sessions never return).
   Oldest idle first. A cold block whose session has since sent another
   request is promoted lazily.
3. Warm blocks, by idle time plus a bonus that grows with how often the
   prefix was used (hits, plus earlier computations of the same hash), minus
   a little per block of depth: shallow blocks serve more requests.
"""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 60000.0
DEPTH_MS = -100.0
COLD_MS = 1e9
MULTI_MS = 120000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}      # id -> block, oldest idle first
        self.blocks = {}   # id -> block, for idle blocks ranked as cold
        self.heap = []     # (key, seq, id, stamp)
        self.warm = {}     # id -> stamp of live heap entry
        self.seq = 0
        self.sess_reqs = Counter()
        self.req_seen = set()
        self.made = Counter()  # hash -> times computed
        self.c = Counter()
        self.sess_idle = {}  # session -> last time one of its prompt blocks turned idle
        self.sess_gap = {}   # session -> longest idle-to-next-request gap seen

    def on_cached(self, block, now):
        self.made[block.hash] += 1
        if block.request not in self.req_seen:
            self.req_seen.add(block.request)
            self.sess_reqs[block.session] += 1
            last = self.sess_idle.get(block.session)
            if last is not None:
                g = now - last
                if g > self.sess_gap.get(block.session, 0.0):
                    self.sess_gap[block.session] = g

    def _cold(self, block):
        return (block.hits == 0 and self.sess_reqs[block.session] <= 1
                and self.made[block.hash] <= 1)

    def _warm(self, block):
        self.seq += 1
        self.warm[block.id] = block.stamp
        uses = block.hits
        bonus = HIT_BONUS_MS * math.log2(1 + uses)
        reqs = self.sess_reqs[block.session]
        if reqs > 1:
            bonus += MULTI_MS
        key = block.idle_since + bonus + DEPTH_MS * block.depth
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_idle(self, block, now):
        if not block.is_output:
            self.sess_idle[block.session] = now
        if block.is_output:
            self.out[block.id] = block
        elif self._cold(block):
            self.seq += 1
            self.warm[block.id] = block.stamp
            self.blocks[block.id] = block
            heapq.heappush(self.heap, (block.idle_since - COLD_MS, self.seq, block.id, block.stamp))
        else:
            self._warm(block)

    def _drop(self, bid):
        self.out.pop(bid, None)
        self.blocks.pop(bid, None)
        self.warm.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        v = []
        for bid in self.out:
            v.append(bid)
            if len(v) >= n:
                return v
        heap, warm, blocks = self.heap, self.warm, self.blocks
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if warm.get(bid) != stamp:
                continue
            b = blocks.pop(bid, None)
            if b is not None and not self._cold(b):
                self._warm(b)  # session came back: re-rank as warm
                continue
            del warm[bid]
            v.append(bid)
        return v

    def stats(self):
        c = dict(self.c)
        c["remade_hashes"] = sum(1 for x in self.made.values() if x > 1)
        return {"c": c}
