"""Tiered eviction.

Idle blocks are evicted from the first non-empty tier:
  0. generated-token blocks (never reused), oldest idle first
  1. blocks of a session's earlier turn that its newest turn did not reuse
     (the newest turn already took every prefix block it matched)
  2. blocks of sessions that have sent only one request so far, oldest first
  3. everything else, by idle_since - K * (session's typical gap between turns)
"""
import heapq
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

OUT, DEAD, SINGLE, LIVE = range(4)
K = 0.5
GAP_PRIOR = 20000.0
ALPHA = 0.3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = [{}, {}, {}]           # OUT, DEAD, SINGLE: insertion-ordered
        self.heap = []                      # LIVE: (key, seq, id, stamp)
        self.seq = 0
        self.where = {}                     # id -> tier
        self.stamp = {}
        self.sess_idle = defaultdict(dict)  # session -> idle ids in SINGLE/LIVE
        self.sess_req = {}
        self.sess_n = defaultdict(int)
        self.sess_last_idle = {}
        self.sess_gap = {}
        self.ev = [0, 0, 0, 0]

    def on_cached(self, block, now):
        s = block.session
        if s is None or self.sess_req.get(s) == block.request:
            return
        self.sess_req[s] = block.request
        self.sess_n[s] += 1
        last = self.sess_last_idle.get(s)
        if last is not None:
            g = now - last
            old = self.sess_gap.get(s)
            self.sess_gap[s] = g if old is None else old + ALPHA * (g - old)
        ids = self.sess_idle.pop(s, None)
        if ids:
            dead = self.tiers[DEAD]
            for bid in ids:
                t = self.where[bid]
                if t != LIVE:
                    self.tiers[t].pop(bid, None)
                self.where[bid] = DEAD
                dead[bid] = None

    def on_idle(self, block, now):
        s = block.session
        bid = block.id
        if s is not None:
            self.sess_last_idle[s] = now
        if block.is_output:
            t = OUT
        elif s is not None and self.sess_n[s] <= 1:
            t = SINGLE
        else:
            t = LIVE
        self.where[bid] = t
        if t == LIVE:
            self.seq += 1
            gap = self.sess_gap.get(s, GAP_PRIOR) if s is not None else GAP_PRIOR
            self.stamp[bid] = block.stamp
            heapq.heappush(self.heap, (now - K * gap, self.seq, bid, block.stamp))
        else:
            self.tiers[t][bid] = None
        if t != OUT and s is not None:
            self.sess_idle[s][bid] = None

    def _drop(self, block):
        bid = block.id
        t = self.where.pop(bid, None)
        if t is None:
            return None
        if t != LIVE:
            self.tiers[t].pop(bid, None)
        self.stamp.pop(bid, None)
        if block.session is not None:
            d = self.sess_idle.get(block.session)
            if d is not None:
                d.pop(bid, None)
        return t

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        t = self._drop(block)
        if t is not None:
            self.ev[t] += 1

    def select_victims(self, n, now):
        v = []
        for tier in self.tiers:
            if len(v) >= n:
                return v
            v += islice(tier, n - len(v))
        heap, where, stamp = self.heap, self.where, self.stamp
        chosen = set()
        while heap and len(v) < n:
            _, _, bid, st = heapq.heappop(heap)
            if where.get(bid) == LIVE and stamp.get(bid) == st and bid not in chosen:
                chosen.add(bid)
                v.append(bid)
        return v

    def stats(self):
        return {"evicted_by_tier": self.ev}
