"""Output blocks first, then LRU. Collects traffic stats."""
import heapq
import math
from collections import Counter

from kvpolicy.policies._heap import HeapPolicy


def _bucket(x, edges):
    for e in edges:
        if x < e:
            return "<%d" % e
    return ">=%d" % edges[-1]


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.c = Counter()
        self.sessions = set()
        self.reqs = set()
        self.gone = {}
        self.gone_out = {}
        self.sess_reqs = {}
        self.tl_p = Counter()
        self.tl_out = Counter()
        self.tl_req = Counter()
        self.tl_hit = Counter()
        self.lastreq = {}
        self.nreq = {}
        self.bonus = params.get("bonus", 4.0)
        self.w = params.get("w", 3.0)
        self.L = 0.0
        self.wout = params.get("wout", 1.0)
        self.wlen = params.get("wlen", 0.0)
        self.rlen = {}

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        v = self.L + 1.0 + self.w * math.log2(1 + block.hits)
        if self.wlen:
            v += self.wlen * math.log2(1 + self.rlen.get(block.request, 0)) / 8.0
        s = block.session
        if s is not None and self.nreq.get(s, 0) >= 2:
            v += self.bonus
        return (1, v)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                if k[0] == 1 and k[1] > self.L:
                    self.L = k[1]
        return victims

    def on_cached(self, block, now):
        c = self.c
        c["cached_out" if block.is_output else "cached_prompt"] += 1
        tb = int(now // 120000)
        if block.is_output:
            self.tl_out[tb] += 1
        else:
            self.tl_p[tb] += 1
        if block.depth == 0 and not block.is_output:
            self.tl_req[tb] += 1
        if block.session is None:
            c["cached_nosess"] += 1
        self.reqs.add(block.request)
        if not block.is_output:
            r = block.request
            if block.depth + 1 > self.rlen.get(r, 0):
                self.rlen[r] = block.depth + 1
        s = block.session
        if s is not None and self.lastreq.get(s) != block.request:
            self.lastreq[s] = block.request
            self.nreq[s] = self.nreq.get(s, 0) + 1
        if self.gone_out.pop(block.hash, None) is not None:
            c["rc_output"] += 1
        e = self.gone.pop(block.hash, None)
        if e is not None:
            sess, hits, depth, t_ev, t_idle = e
            c["rc"] += 1
            c["rc_same" if sess == block.session and sess is not None else "rc_other"] += 1
            c["rc_hits" + _bucket(hits, (1, 2, 5, 20))] += 1
            c["rc_depth" + _bucket(depth, (16, 64, 256))] += 1
            c["rc_after" + _bucket(now - t_ev, (10000, 60000, 300000, 1000000))] += 1
            c["rc_idlelen" + _bucket(t_ev - t_idle, (10000, 60000, 300000, 1000000))] += 1
        sc = self.sess_reqs
        if block.session is not None and block.depth == 0:
            sc[block.session] = sc.get(block.session, 0) + 1

    def on_hit(self, block, now, was_idle):
        super().on_hit(block, now, was_idle)
        c = self.c
        c["hit"] += 1
        self.tl_hit[int(now // 120000)] += 1
        if block.is_output:
            c["hit_output"] += 1
        c["hit_depth" + _bucket(block.depth, (4, 16, 64, 128, 256, 512))] += 1
        c["hitsfirst" if block.hits == 1 else "hitsrepeat"] += 1
        c["hit_n" + _bucket(block.hits, (2, 3, 5, 10, 50, 200))] += 1
        if was_idle and block.idle_since is not None:
            c["hit_gap" + _bucket(now - block.idle_since, (1000, 10000, 60000, 300000, 1000000))] += 1

    def on_evicted(self, block, now):
        super().on_evicted(block, now)
        c = self.c
        c["ev_hits" + _bucket(block.hits, (1, 2, 5, 20))] += 1
        c["ev_depth" + _bucket(block.depth, (16, 64, 256))] += 1
        if block.is_output:
            self.gone_out[block.hash] = 1
        else:
            self.gone[block.hash] = (block.session, block.hits, block.depth, now,
                                     block.idle_since if block.idle_since is not None else now)
            c["ev_p_idlelen" + _bucket(now - (block.idle_since or now), (10000, 60000, 300000, 1000000))] += 1

    def stats(self):
        d = dict(self.c)
        d["requests"] = len(self.reqs)
        d["sessions"] = len(self.sess_reqs)
        d["timeline"] = " | ".join("%d:%d/%d/%d/%d" % (k, self.tl_req[k], self.tl_p[k], self.tl_hit[k], self.tl_out[k])
                                   for k in sorted(set(self.tl_p) | set(self.tl_out)))
        d["sess_multi"] = sum(1 for v in self.sess_reqs.values() if v > 1)
        return d
