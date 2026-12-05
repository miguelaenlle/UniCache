"""Output blocks first, then LRU. Collects traffic statistics."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.c = Counter()
        self.gap = Counter()       # idle->hit gap buckets (s)
        self.sess_reqs = {}
        self.last_req = {}
        self.cat = {}
        self.evage = Counter()
        self.everhit = set()
        self.evh = {}
        self.reseen = set()
        self.slen = {}
        self.regap = Counter()
        self.last_sess_hit = {}

    W = 0.0       # ms bonus per hit
    HCAP = 3
    S = 600000.0# ms bonus if block was reused or session has >= 2 requests
    R = 0.0       # ms bonus if this prefix was recomputed after an eviction
    D = 1000.0
    DCAP = 64
    DL = 0.0  # ms penalty per block of the session's longest prompt    # ms penalty per block of depth

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = (now + self.W * min(block.hits, self.HCAP) - self.D * min(block.depth, self.DCAP)
             - self.DL * self.slen.get(block.session, 0))
        if block.hits or self.sess_reqs.get(block.session, 0) >= 2:
            k += self.S
        if block.hash in self.reseen:
            k += self.R
        return k

    def on_cached(self, block, now):
        c = self.c
        c["cached_out" if block.is_output else "cached_prompt"] += 1
        e = self.evh.pop(block.hash, None)
        if e is not None:
            if block.hash in self.reseen:
                c["re_again"] += 1
            self.reseen.add(block.hash)
            c["re_" + e[0]] += 1
            c["red%d_%s" % (e[3], e[0])] += 1
            c["re_same" if e[2] == block.session else "re_other"] += 1
            g = (now - e[1]) / 1000.0
            b = 0
            while (1 << b) < g and b < 12:
                b += 1
            self.regap["<=%ds" % (1 << b)] += 1
        if block.session is None:
            c["cached_nosess"] += 1
        else:
            s = block.session
            if not block.is_output and block.depth > self.slen.get(s, 0):
                self.slen[s] = block.depth
            if self.last_req.get(s) != block.request:
                self.last_req[s] = block.request
                self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
            if not block.is_output:
                t = 1 if self.sess_reqs[s] == 1 else 2
                self.cat[block.id] = t
                c["cached_t%d" % t] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        c = self.c
        c["hit"] += 1
        c["hit_out" if block.is_output else "hit_prompt"] += 1
        c["hit_h%d" % min(block.hits, 5)] += 1
        t = self.cat.get(block.id)
        if t is not None:
            c["hit_t%d" % t] += 1
            if block.id not in self.everhit:
                self.everhit.add(block.id)
                c["firsthit_t%d" % t] += 1
                if block.session == self.last_sess_hit.get(block.request):
                    pass
        if block.session is None:
            c["hit_nosess"] += 1
        if block.depth < 64:
            c["hit_d<64"] += 1
        if was_idle and block.idle_since is not None:
            g = (now - block.idle_since) / 1000.0
            b = 0
            while (1 << b) < g and b < 12:
                b += 1
            self.gap["<=%ds" % (1 << b)] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        c = self.c
        c["ev"] += 1
        c["now_s"] = int(now / 1000)
        if not block.is_output:
            t = self.cat.pop(block.id, 0)
            lab = "t%d_h%d" % (t, min(block.hits, 3))
            c["ev_" + lab] += 1
            d = block.depth
            db = 0
            while (8 << db) <= d and db < 6:
                db += 1
            c["evd%d_%s" % (db, lab)] += 1
            self.evh[block.hash] = (lab, now, block.session, db)
            if block.idle_since is not None:
                g = (now - block.idle_since) / 1000.0
                b = 0
                while (1 << b) < g and b < 12:
                    b += 1
                self.evage["<=%ds" % (1 << b)] += 1
        c["ev_h%d" % min(block.hits, 5)] += 1
        if block.is_output:
            c["ev_out"] += 1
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
        d = dict(self.c)
        d["gap"] = dict(self.gap)
        d["evage"] = dict(self.evage)
        d["regap"] = dict(self.regap)
        d["sessions"] = len(self.sess_reqs)
        d["sess_req_hist"] = dict(Counter(min(v, 30) for v in self.sess_reqs.values()))
        return d
