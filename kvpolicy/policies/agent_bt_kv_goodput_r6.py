"""Output blocks first; prompt blocks by idle time plus a protection bonus
for blocks that were reused and blocks of sessions with several requests."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_BONUS = 300000.0      # ms of extra life per past hit (capped)
SESSION_BONUS = 600000.0  # ms of extra life for sessions with two requests
SESSION_BONUS3 = 1800000.0  # ... with three or more
DEPTH_PENALTY = -300.0  # ms less life per block of depth


def bucket(ms):
    b = 0
    while ms >= 1000 and b < 12:
        ms /= 2
        b += 1
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_reqs = {}   # session -> set of request ids (small)
        self.evicted = {}     # hash -> (evict time, idle_since)
        self.c = Counter()
        self.tmax = 0.0
        self.last_req = None
        self.prev = (None, -1, 0.0)

    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        k = now + HIT_BONUS * min(block.hits, 3) - DEPTH_PENALTY * block.depth
        s = block.session
        if s is not None:
            m = len(self.sess_reqs.get(s, ()))
            if m >= 3:
                k += SESSION_BONUS3
            elif m == 2:
                k += SESSION_BONUS
        return k

    def on_cached(self, block, now):
        self.tmax = now
        s = block.session
        if s is not None:
            r = self.sess_reqs.get(s)
            if r is None:
                self.sess_reqs[s] = r = set()
            if len(r) < 3:
                r.add(block.request)
        w = int(now // 1800000)
        if block.request != self.last_req:
            self.last_req = block.request
            self.c["w%02d_req" % w] += 1
        if not block.is_output:
            self.c["w%02d_miss" % w] += 1
            info = self.evicted.pop(block.hash, None)
            if info is not None:
                self.c["rc_since_ev_%d" % bucket(now - info[0])] += 1
                self.c["rc_idle_at_ev_%d" % bucket(info[0] - info[1])] += 1
                self.c["rcc_" + info[2]] += 1
                if now - info[0] < 1800000:
                    self.c["rcc30_" + info[2]] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = self.key(block, now)
        # A request releases its blocks tail to head: keep each prefix block
        # at least as protected as the block after it, so it is not evicted
        # first and orphans its descendants.
        pt, pd, pk = self.prev
        if not block.is_output:
            if pt == now and pd == block.depth + 1 and pk > k:
                k = pk
            self.prev = (now, block.depth, k)
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.c["w%02d_hit" % int(now // 1800000)] += 1
        if was_idle and block.idle_since is not None:
            self.c["hit_idle_%d" % bucket(now - block.idle_since)] += 1
            s = block.session
            self.c["hit_multi" if s is not None and len(self.sess_reqs.get(s, ())) >= 2 else "hit_single"] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            s = block.session
            cat = "%s_h%d" % ("none" if s is None else "m%d" % min(len(self.sess_reqs.get(s, ())), 3),
                              min(block.hits, 2))
            self.c["evc_" + cat] += 1
            self.evicted[block.hash] = (now, block.idle_since or now, cat)
            self.c["ev_idle_%d" % bucket(now - (block.idle_since or now))] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        d = dict(self.c)
        d["tmax"] = self.tmax
        d["sessions"] = len(self.sess_reqs)
        d["multi_sessions"] = sum(1 for r in self.sess_reqs.values() if len(r) >= 2)
        return d
