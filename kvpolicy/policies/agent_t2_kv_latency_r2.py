"""Output blocks first; then prompt blocks ranked by idle time plus a bonus for
blocks likely to be reused (multi-turn sessions, shared prefixes)."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

SESS_BONUS = 200000.0  # ms of extra life for a session that has had >= 2 requests
NEW_BONUS = 15000.0    # ms for a session seen only once so far
HIT_BONUS = 100000.0
MULTI_HIT_BONUS = 100000.0
LONG_SESS = 10
SHORT_SESS_BONUS = 160000.0  # ms of extra life for a block that has been reused


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.blocks = {}  # id -> (Block, time it turned idle)
        self.vkey = {}
        self.sess_gap = {}  # session -> smoothed gap between a request ending and the next starting
        self.seq = 0
        self.sess_reqs = defaultdict(set)
        self.sess_end = {}
        self.gaps = []
        self.c = defaultdict(int)
        self.evicted = {}

    def key(self, block, now):
        if block.is_output:
            return -1e18
        s = block.session
        multi = s is not None and len(self.sess_reqs[s]) >= 2
        if multi:
            b = SESS_BONUS if len(self.sess_reqs[s]) >= LONG_SESS else SHORT_SESS_BONUS
            b += MULTI_HIT_BONUS if block.hits else 0.0
        else:
            b = HIT_BONUS if block.hits else 0.0
        return now + b - block.depth

    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            reqs = self.sess_reqs[s]
            if block.request not in reqs:
                reqs.add(block.request)
        if not block.is_output:
            e = self.evicted.pop(block.hash, None)
            if e is not None:
                self.c["re_" + e] += 1

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_end[block.session] = now
        self.seq += 1
        self.blocks[block.id] = (block, now)
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        e = self.blocks.pop(block.id, None)
        v = self.vkey.pop(block.id, None)
        if v is None:
            self.c["x_foreign"] += 1
        elif not block.is_output:
            s = block.session
            n = len(self.sess_reqs[s]) if s is not None else -1
            self.c["x_k%d_n%d_now%d" % (min(max(int((v[0] - v[1]) / 50000), -5), 9), min(v[2], 2), min(n, 2))] += 1
        if not block.is_output and e is not None:
            s = block.session
            n = min(len(self.sess_reqs[s]), 2) if s is not None else 0
            age = min(int((now - e[1]) / 10000), 20)
            cat = "m%d_h%d_a%d" % (n, min(block.hits, 1), age)
            self.c["ev_" + cat] += 1
            self.evicted[block.hash] = cat

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                # the session may have become multi-turn since the key was set
                block, t = self.blocks[bid]
                k2 = self.key(block, t)
                if k2 > k:
                    self.seq += 1
                    heapq.heappush(heap, (k2, self.seq, bid, stamp))
                    continue
                del idle[bid]
                victims.append(bid)
                self.vkey[bid] = (k, now, len(self.sess_reqs[block.session]) if block.session is not None else -1)
        return victims

    def stats(self):
        d = {}
        for k in sorted(self.c):
            if k.startswith("x_"):
                d[k] = self.c[k]
            if k.startswith("ev_"):
                d[k[3:]] = "%d re %d" % (self.c[k], self.c.get("re_" + k[3:], 0))
        g = sorted(self.gaps)
        if g:
            d["gap_pcts_ms"] = [round(g[int(len(g) * q)]) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]
            d["ngaps"] = len(g)
        return d
