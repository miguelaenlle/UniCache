"""Output blocks first; prompt blocks ranked by a time-shifted LRU key.

key = time the block turned idle + bonuses (ms); smallest key is evicted.
A bonus of B lets a block outlive plain-LRU peers that went idle up to B ms
later.

Observed on this workload (via stats()):
- most reuse is across sessions (shared prefixes), about 2:1 over same-session;
- the gap between a session's turns is usually far longer than the cache
  horizon, but a session whose previous gap was short tends to stay quick.

Hits are attributed to the request that made them: the engine reports a
request's prefix hits and then, at the same clock, its first newly cached
block, which carries the request's session.
"""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

CROSS_BONUS = 40000.0   # times log2(1 + cross-session hits on this prefix)
CROSS_CAP = 64
SAME_BONUS = 10000.0    # block has been hit (any hit)
QUICK_BONUS = 100000.0  # session's last inter-turn gap was short
QUICK_GAP = 40000.0
GHOST_MAX = 200000
DEPTH_MS = 0.0        # deeper blocks go first (a missing head orphans them)
LONG_FIRST = 512        # blocks; first turns this long often return quickly
LONG_FIRST_P = 0.3
HOLD_MULT = 2.0
HOLD_BASE = 10000.0
HOLD_MAX = 90000.0
SESSION_ON = 1.0
SIZE_REF = 256
SIZE_EXP = -0.3
CROSS_HALF_LIFE = 300000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.cross = {}                # prefix hash -> [decayed cross-session hits, clock]
        self.sess_last = {}            # session -> clock its last block went idle
        self.quick = {}                # session -> last gap was short
        self.seen_req = set()
        self.pending = []
        self.pending_t = None
        self.st = defaultdict(int)
        self.pgap = {}
        self.horizon = []
        self.ncalls = 0
        self.slen = {}
        self.ghost = {}               # evicted prompt hash -> session (bounded)
        self.again = {}                # hashes recomputed by their own session

    def on_cached(self, block, now):
        g = self.ghost.pop(block.hash, None)
        if g is not None:
            # recomputed after we evicted it: that eviction cost a reuse
            if g != block.session:
                self.bump(block.hash, now)
            else:
                self.again[block.hash] = None
                if len(self.again) > GHOST_MAX:
                    del self.again[next(iter(self.again))]
        r = block.request
        if r in self.seen_req:
            if self.pending:
                self.pending = []
            return
        self.seen_req.add(r)
        s = block.session
        ph = self.pending
        if ph:
            if self.pending_t == now:
                for b in ph:
                    if b.session != s:
                        self.bump(b.hash, now)
            self.pending = []
        if s is not None:
            last = self.sess_last.get(s)
            st = self.st
            if last is not None:
                gap = now - last
                q = gap < QUICK_GAP
                pg = self.pgap.get(s)
                if pg is None:
                    L = self.slen.get(s, 0)
                    b = 0 if L < 32 else 1 if L < 128 else 2 if L < 256 else 3 if L < 512 else 4
                    st["first_len%d_%d" % (b, q)] += 1
                else:
                    b = 0 if pg < 10000 else 1 if pg < 20000 else 2 if pg < 40000 else 3 if pg < 100000 else 4
                    st["prev%d_%d" % (b, q)] += 1
                self.pgap[s] = gap
                p = (0.88 if gap < 20000 else 0.74 if gap < 40000
                     else 0.41 if gap < 100000 else 0.06)
                self.quick[s] = p * QUICK_BONUS
            else:
                st["first_req"] += 1

    def bump(self, h, now):
        e = self.cross.get(h)
        if e is None:
            self.cross[h] = [1.0, now]
        else:
            e[0] = e[0] * 0.5 ** ((now - e[1]) / CROSS_HALF_LIFE) + 1.0
            e[1] = now

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now - DEPTH_MS * block.depth
        e = self.cross.get(block.hash)
        c = e[0] * 0.5 ** ((now - e[1]) / CROSS_HALF_LIFE) if e else 0.0
        if c > 0.05:
            k += CROSS_BONUS * math.log2(1 + min(c, CROSS_CAP))
        elif block.hits:
            k += SAME_BONUS
        s = block.session
        if s is not None:
            b = self.quick.get(s)
            if b is None:
                b = QUICK_BONUS * LONG_FIRST_P if self.slen.get(s, 0) >= LONG_FIRST else 0.0
            L = self.slen.get(s, 1)
            if L > SIZE_REF:
                b *= (SIZE_REF / L) ** SIZE_EXP
            k += b * SESSION_ON
        return k

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_last[block.session] = now
            if not block.is_output and block.depth >= self.slen.get(block.session, 0):
                self.slen[block.session] = block.depth + 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if self.pending_t != now:
            self.pending = []
            self.pending_t = now
        self.pending.append(block)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            ghost = self.ghost
            ghost[block.hash] = block.session
            if len(ghost) > GHOST_MAX:
                del ghost[next(iter(ghost))]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            key, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                if key > -1e17:
                    self.ncalls += 1
                    if self.ncalls % 50 == 0:
                        self.horizon.append(now - key)
        return victims

    def stats(self):
        d = dict(sorted(self.st.items()))
        d["cross_hashes"] = len(self.cross)
        a = sorted(self.horizon)
        if a:
            d["horizon_q"] = [round(a[int(q * (len(a) - 1))]) for q in (0.01, 0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]
        return d
