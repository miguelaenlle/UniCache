"""Evict generated-token blocks first; rank prompt blocks by when they went
idle, pushed later for blocks that have been reused and for sessions that
keep coming back.
"""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS = 120000.0    # ms of extra life for a block that has been reused
SHARED_BONUS = 120000.0  # more on top for a block reused beyond its own session
TURN_BONUS = 5000.0     # ms per earlier turn of the block's session
TURN_CAP = 10
FAST_GAP = 15000.0      # sessions that typically return within this (ms) ...
FAST_BONUS = 30000.0    # ... get this much extra life


def _bucket(t):
    return "1" if t <= 1 else "2-5" if t <= 5 else "6-20" if t <= 20 else "21+"


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.turns = defaultdict(int)       # session -> requests seen
        self.last_req = {}                  # session -> latest request id
        self.last_idle = {}                 # session -> time its blocks last went idle
        self.gaps = defaultdict(list)
        self.sgap = {}                      # session -> smoothed gap between turns, ms
        self.st = defaultdict(int)
        self.ev = {}                        # evicted prompt hash -> class

    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        t = self.turns[block.session] if block.session is not None else 0
        k = now + TURN_BONUS * min(t, TURN_CAP)
        g = self.sgap.get(block.session)
        if g is not None and g < FAST_GAP:
            k += FAST_BONUS
        if block.hits:
            k += HIT_BONUS
            if block.session is None or block.hits > t:
                k += SHARED_BONUS
        return k

    def _seen(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            t = self.turns[s]
            if t:
                li = self.last_idle.get(s)
                if li is not None:
                    g = now - li
                    self.gaps[_bucket(t)].append(g)
                    old = self.sgap.get(s)
                    self.sgap[s] = g if old is None else 0.5 * (old + g)
            self.turns[s] = t + 1

    def on_cached(self, block, now):
        self._seen(block, now)
        if not block.is_output:
            self.st["prompt_blocks"] += 1
            info = self.ev.pop(block.hash, None)
            if info is not None:
                self.st["redo_" + info] += 1

    def on_idle(self, block, now):
        if block.session is not None:
            self.last_idle[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output:
            t = self.turns[block.session] if block.session is not None else 0
            age = now - block.idle_since
            a = "a<10s" if age < 10000 else "a<60s" if age < 60000 else "a>60s"
            cls = "h%d_t%s_%s_%s" % (min(block.hits, 2), _bucket(t),
                                    "sh" if (block.session is None or block.hits > t) else "pr", a)
            self.ev[block.hash] = cls
            self.st["ev_" + cls] += 1
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        d = dict(self.st)
        t = list(self.turns.values())
        d["sessions"] = len(t)
        for b in ("1", "2-5", "6-20", "21+"):
            d["sess_final_" + b] = sum(1 for x in t if _bucket(x) == b)
            g = sorted(self.gaps[b])
            if g:
                d["gap_%s_n" % b] = len(g)
                for q in (10, 50, 90):
                    d["gap_%s_p%d" % (b, q)] = round(g[len(g) * q // 100])
        return d
