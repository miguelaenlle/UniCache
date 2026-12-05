"""Frequency-aware eviction with aging (GDSF-style), output blocks first.

Each prompt-block hash keeps a use count that survives eviction (a bounded
ghost table), so a prefix that keeps coming back is protected even after it
was evicted once. A block's key when it turns idle is L + uses, where L is the
key of the last evicted block (aging). Blocks whose prefix was evicted are dead
and go first.
"""
import heapq
from collections import Counter, OrderedDict

from kvpolicy.api import Policy as Base

GHOST = 400000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.T = params.get("T", 60000.0)
        self.a = params.get("a", 300.0)
        self.cap = params.get("cap", 4)
        self.Ts = params.get("Ts", 300000.0)
        self.sess_last = {}
        self.ev_time = {}
        self.sess_n = {}
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.dead = {}           # idle ids whose prefix is gone (evict first)
        self.uses = OrderedDict()  # hash -> uses (ghost-bounded)
        self.req_blocks = {}     # request -> {depth: id}
        self.blk = {}            # id -> (request, depth)
        self.L = 0.0
        self.seq = 0
        self.c = Counter()

    def _use(self, h):
        u = self.uses.pop(h, 0) + 1
        self.uses[h] = u
        if len(self.uses) > GHOST:
            self.uses.popitem(last=False)
        return u

    def on_cached(self, block, now):
        if block.is_output:
            return
        s = block.session
        if s is not None:
            last = self.sess_last.get(s)
            if last != block.request:
                self.sess_last[s] = block.request
                self.sess_n[s] = self.sess_n.get(s, 0) + 1
        self._use(block.hash)
        et = self.ev_time.pop(block.hash, None)
        if et is not None:
            g = now - et
            gk = "<30s" if g < 3e4 else "<2m" if g < 1.2e5 else "<10m" if g < 6e5 else "<30m" if g < 1.8e6 else ">=30m"
            dk = "shallow" if block.depth < 128 else "deep"
            self.c["re_" + dk + gk] += 1
        rb = self.req_blocks.get(block.request)
        if rb is None:
            rb = self.req_blocks[block.request] = {}
        rb[block.depth] = block.id
        self.blk[block.id] = (block.request, block.depth)

    def on_idle(self, block, now):
        self.seq += 1
        if block.is_output:
            k = -1e18
        elif block.id in self.dead:
            k = -1e17
        else:
            k = now + self.T * min(self.uses.get(block.hash, 1) - 1, self.cap) - self.a * block.depth
            if block.session is not None and self.sess_n.get(block.session, 0) >= 2:
                k += self.Ts
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if not block.is_output:
            self._use(block.hash)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.dead.pop(block.id, None)
        if not block.is_output:
            self.ev_time[block.hash] = now
            if len(self.ev_time) > GHOST:
                self.ev_time.pop(next(iter(self.ev_time)))
            if block.idle_since is not None:
                self.c["ev_age_sum"] += now - block.idle_since
                self.c["ev_n"] += 1
        info = self.blk.pop(block.id, None)
        if info is None:
            return
        req, d = info
        rb = self.req_blocks.get(req)
        if rb is None:
            return
        rb.pop(d, None)
        # deeper blocks computed by the same request are now unreachable
        for dd in [x for x in rb if x > d]:
            bid = rb.pop(dd)
            self.blk.pop(bid, None)
            self.dead[bid] = None
            st = self.idle.get(bid)
            if st is not None:
                self.seq += 1
                heapq.heappush(self.heap, (-1e17, self.seq, bid, st))
        if not rb:
            del self.req_blocks[req]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        c = self.c
        c["calls"] += 1
        c["n_sum"] += n
        li = len(idle)
        c["idle_sum"] += li
        k = "idle<500" if li < 500 else "idle<2000" if li < 2000 else "idle<6000" if li < 6000 else "idle>=6000"
        c[k] += 1
        if now > 3600000 * 2:
            c["late_calls"] += 1
            c["late_idle_sum"] += li
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                if k > self.L:
                    self.L = k
        return victims

    def stats(self):
        d = dict(self.c)
        d["miss_by_min"] = {k: self.c["m%d" % k] for k in range(0, 200) if self.c["m%d" % k] or self.c["h%d" % k]}
        d["hit_by_min"] = {k: self.c["h%d" % k] for k in range(0, 200) if self.c["m%d" % k] or self.c["h%d" % k]}
        for k in list(d):
            if k[0] in "mh" and k[1:].isdigit():
                del d[k]
        d["L"] = self.L
        return d
