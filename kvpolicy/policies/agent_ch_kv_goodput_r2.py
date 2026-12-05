"""Tiered, hit-aware LRU.

Output blocks go first (never reused). Prompt blocks are ranked by when they
turned idle plus a bonus for each time they were reused, so shared prefixes
outlive one-off prompts.
"""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 10000.0   # extra idle-lifetime per log2(1+hits)
COLD_PENALTY_MS = 0.0  # head start toward eviction for never-hit blocks
SHORT_BLOCKS = 31        # prompts under 512 tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.req_len = {}          # request -> max prompt depth seen
        self.gone = {}             # hash -> (hits, depth, len class) of evicted prompt blocks
        self.c = Counter()

    def cls_of(self, block):
        n = self.req_len.get(block.request, 0) + 1
        return "s" if n < 32 else ("m" if n < 256 else "l")

    def on_cached(self, block, now):
        if block.is_output:
            return
        d = self.req_len.get(block.request, -1)
        if block.depth > d:
            self.req_len[block.request] = block.depth
        info = self.gone.pop(block.hash, None)
        if info is not None:
            self.c["recomp_h%d_%s" % (min(info[0], 3), info[2])] += 1
            self.c["recomp_gap_s_%d" % min(int((now - info[3]) / 10000), 30)] += 1
            self.c["recomp_d%d" % min(info[1] // 128, 9)] += 1

    def key(self, block, now):
        if block.is_output:
            return -1e18
        h = block.hits
        if h == 0 and self.req_len.get(block.request, 0) < SHORT_BLOCKS:
            return now - 1e15  # short one-off prompts: never reused here
        t = now + HIT_BONUS_MS * math.log2(1 + h)
        if h == 0:
            t -= COLD_PENALTY_MS
        return t

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        # tail before head on ties: deeper blocks get lower seq-ordered key
        heapq.heappush(self.heap, (self.key(block, now), -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.c["hit_idle" if was_idle else "hit_busy"] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output:
            self.c["ev_out"] += 1
            return
        cls = self.cls_of(block)
        if block.idle_since is not None:
            a = (now - block.idle_since) / 1000.0
            self.c["age_%s_%s" % (cls, "lt1" if a < 1 else "lt5" if a < 5 else "lt20" if a < 20 else "lt60" if a < 60 else "ge60")] += 1
        self.c["ev_h%d_%s" % (min(block.hits, 3), cls)] += 1
        if cls != "s":
            self.c["ev_d%d" % min(block.depth // 128, 9)] += 1
        self.gone[block.hash] = (block.hits, block.depth, cls, now)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return dict(sorted(self.c.items()))
