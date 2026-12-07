"""Output blocks first, then LRU; collects traffic stats."""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base


W = 10000.0  # ms of extra lifetime per doubling of hits
FRESH = 32  # request whose first computed block is shallower: no shared prefix
FRESH_BONUS = 300000.0
MT_BONUS = 300000.0
H0 = 600000.0
GAP_MAX = 1e18   # sessions whose last turn gap exceeds this get no bonus
GAP_MULT = 1e9   # bonus = min(MT_BONUS, GAP_MULT * last gap)


def bucket(x, edges):
    for e in edges:
        if x < e:
            return "<%s" % e
    return ">=%s" % edges[-1]


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.c = Counter()
        self.hit_prev = Counter()     # hits count before this hit
        self.hit_age = Counter()      # idle time at hit (s)
        self.hit_depth = Counter()
        self.ev_hits = Counter()      # hits of evicted blocks
        self.ev_age = Counter()
        self.evicted = {}
        self.req_first = {}
        self.ev0 = Counter()
        self.t0 = None
        self.t1 = None
        self.sess = {}
        self.turn_gap = Counter()
        self.nreq = Counter()
        self.gap_pair = Counter()
        self.rec_depth = Counter()
        self.rec_hits = Counter()
        self.rec_gap = Counter()
        self.first_same = Counter()

    def cls(self, block):
        f = self.req_first.get(block.request, 0)
        return "f%s_o%s" % (bucket(f, [1, 32, 128, 256]), bucket(block.depth - f, [8, 32, 128, 256]))

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        k = now
        if block.hits:
            k += H0 + W * math.log2(1 + block.hits)
        elif self.req_first.get(block.request, 0) < FRESH:
            k += FRESH_BONUS
        s = self.sess.get(block.session)
        if s is not None and s[2] >= 2:
            if s[3] < GAP_MAX:
                k += min(MT_BONUS, GAP_MULT * s[3])
        return (1, k)

    def on_cached(self, block, now):
        self.c["cached"] += 1
        if block.request not in self.req_first:
            self.req_first[block.request] = block.depth
        if self.t0 is None:
            self.t0 = now
        self.t1 = now
        s = self.sess.get(block.session)
        if s is None:
            self.sess[block.session] = [block.request, now, 1, 0.0]
        elif s[0] != block.request:
            self.turn_gap[bucket((now - s[1]) / 1000, [10, 30, 60, 120, 300, 600, 1200])] += 1
            if s[2] >= 2:
                self.gap_pair[(bucket(s[3] / 1000, [120, 300, 600]), bucket((now - s[1]) / 1000, [120, 300, 600]))] += 1
            s[3] = now - s[1]
            s[0] = block.request
            s[2] += 1
            self.nreq[min(s[2], 6)] += 1
            s[1] = now
        else:
            s[1] = now
        e = self.evicted.pop(block.hash, None)
        if e is not None:
            d, h, s, t = e
            self.c["rec"] += 1
            self.rec_depth[bucket(d, [8, 32, 128, 256, 512])] += 1
            self.rec_hits[bucket(h, [1, 2, 5, 20, 100])] += 1
            self.rec_gap[bucket((now - t) / 1000, [1, 10, 30, 60, 120, 300, 600])] += 1
            self.c["rec_same_sess"] += (s == block.session)
        if block.is_output:
            self.c["cached_out"] += 1
        if block.session is not None:
            self.c["cached_sess"] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.c["hit"] += 1
        if was_idle:
            self.c["hit_idle"] += 1
            self.hit_age[bucket((now - block.idle_since) / 1000, [1, 10, 30, 60, 120, 300, 600])] += 1
        if block.is_output:
            self.c["hit_out"] += 1
        if block.hits == 1 and not block.is_output:
            self.first_same[self.cls(block)] += 1
        self.hit_prev[bucket(block.hits, [1, 2, 5, 20, 100])] += 1
        self.hit_depth[bucket(block.depth, [8, 32, 128, 256, 512])] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.hits == 0 and not block.is_output:
            self.ev0[self.cls(block)] += 1
        if not block.is_output:
            self.evicted[block.hash] = (block.depth, block.hits, block.session, now)
            if len(self.evicted) > 3000000:
                self.evicted.clear()
        self.ev_hits[bucket(block.hits, [1, 2, 5, 20, 100])] += 1
        if block.idle_since is not None:
            self.ev_age[bucket((now - block.idle_since) / 1000, [1, 10, 30, 60, 120, 300, 600])] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {
            "c": dict(self.c),
            "hit_prev": dict(self.hit_prev),
            "hit_age": dict(self.hit_age),
            "hit_depth": dict(self.hit_depth),
            "ev_hits": dict(self.ev_hits),
            "ev_age": dict(self.ev_age),
            "rec_depth": dict(self.rec_depth),
            "rec_hits": dict(self.rec_hits),
            "rec_gap": dict(self.rec_gap),
            "first_hit_cls": dict(self.first_same),
            "ev0_cls": dict(self.ev0),
            "duration_s": (self.t1 - self.t0) / 1000,
            "turn_gap": dict(self.turn_gap),
            "nreq": dict(self.nreq),
            "gap_pair": {"%s|%s" % k: v for k, v in self.gap_pair.items()},
        }
