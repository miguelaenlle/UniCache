"""Aged-priority eviction: LRU clock shifted by a bonus for blocks that have
proved reusable (hits) and a penalty for generated-token blocks."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS = 80000.0  # ms of extra life per log2(1+hits)
SESS_BONUS = 0.0
DEPTH_W = 0.0  # ms earlier eviction per block of depth
TIER = (0.0, 30000.0, 45000.0, 120000.0)  # ms of extra life by past hits
MODE = "lru"
LFU_W = 1.0
OUTPUT_PENALTY = 1e12
BUCKET = 120000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.L = 0.0
        self.st = defaultdict(int)
        self.sess_reqs = defaultdict(set)
        self.ts_c = defaultdict(int)
        self.ts_h = defaultdict(int)
        self.ts_r = defaultdict(int)
        self.ts_age = defaultdict(float)
        self.ts_ev = defaultdict(int)
        self.reqs = set()
        self.cats = {}
        self.ts_sel = defaultdict(int)
        self.ts_idle = defaultdict(int)
        self.ts_n = defaultdict(int)
        self.ci = defaultdict(int)
        self.ch = defaultdict(int)
        self.cg = defaultdict(float)

    def key(self, block, now):
        if block.is_output:
            return now - OUTPUT_PENALTY
        if MODE == "lfuda":
            return self.L + block.hits * LFU_W
        k = now + HIT_BONUS * math.log2(1 + block.hits) - DEPTH_W * block.depth
        s = block.session
        if s is not None and len(self.sess_reqs.get(s, ())) > 1:
            k += SESS_BONUS
        return k

    def on_cached(self, block, now):
        self.st["cached"] += 1
        b = int(now // BUCKET)
        self.ts_c[b] += 1
        if block.request not in self.reqs:
            self.reqs.add(block.request)
            self.ts_r[b] += 1
        if block.is_output:
            self.st["cached_out"] += 1
        if block.session is not None:
            self.sess_reqs[block.session].add(block.request)

    def cat(self, block):
        if block.is_output:
            return "out"
        d = block.depth
        db = "d<8" if d < 8 else "d<32" if d < 32 else "d<128" if d < 128 else "d<256" if d < 256 else "d>=256"
        s = block.session
        m = "M" if s is not None and len(self.sess_reqs.get(s, ())) > 1 else "S"
        return "h%d %s %s" % (min(block.hits, 3), db, m)

    def on_idle(self, block, now):
        c = self.cat(block)
        self.cats[block.id] = (c, now)
        self.ci[c] += 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        st = self.st
        st["hit"] += 1
        self.ts_h[int(now // BUCKET)] += 1
        if was_idle:
            e = self.cats.pop(block.id, None)
            if e is not None:
                self.ch[e[0]] += 1
                self.cg[e[0]] += now - e[1]
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.st["ev_hits0" if block.hits == 0 else "ev_hitsN"] += 1
        if not block.is_output and block.idle_since is not None:
            b = int(now // BUCKET)
            self.ts_ev[b] += 1
            self.ts_age[b] += now - block.idle_since
        self.cats.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        b = int(now // BUCKET)
        self.ts_sel[b] += 1
        self.ts_idle[b] += len(idle)
        self.ts_n[b] += n
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                if k > self.L:
                    self.L = k
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        out = dict(self.st)
        out["ts"] = " ".join("%d:%d/%d/%d/%d" % (
            b, self.ts_r[b], self.ts_idle[b] // max(1, self.ts_sel[b]),
            self.ts_h[b], self.ts_age[b] / max(1, self.ts_ev[b]) / 1000)
            for b in sorted(self.ts_c))
        return out
