"""Output blocks first, then LRU. Collects traffic stats."""
import heapq
import math
from collections import defaultdict, deque

from kvpolicy.api import Policy as Base


def _bucket(x, edges):
    for e in edges:
        if x < e:
            return "<%g" % e
    return ">=%g" % edges[-1]


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.st = defaultdict(int)
        self.W = params.get("W", 60000.0)
        self.B = params.get("B", 0.0)
        self.sess_reqs = defaultdict(set)
        self.ghost = {}
        self.oghost = {}
        self.short_t = -1e18
        self.SW = params.get("SW", 0.0)
        self.preempted = set()
        self.oq = deque()
        self.G = params.get("G", 0.0)
        self.C = params.get("C", -100.0)
        self.extra = {}
        self.rev = {}
        self.D = params.get("D", 50.0)
        self.GH = params.get("GH", 4 * capacity_blocks)

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        pri = now + self.W * math.log2(1 + self.rev.get(block.id, 0))
        s = block.session
        if s is not None and len(self.sess_reqs.get(s, ())) >= 2:
            pri += self.B
        return (1, pri)

    def on_cached(self, block, now):
        self.st["cached_out" if block.is_output else "cached_prompt"] += 1
        s = block.session
        if s is None:
            self.st["cached_nosession"] += 1
        if not block.is_output:
            self.st["cached_depth" + _bucket(block.depth, (4, 16, 64, 128, 256, 512))] += 1
        if block.is_output and block.hash in self.oghost:
            self.st["re_out"] += 1
            self.st["re_out_tag%d" % (block.request in self.preempted)] += 1
            self.st["re_out_gap" + _bucket(now - self.oghost.pop(block.hash), (1e3, 1e4, 6e4, 3e5))] += 1
        if not block.is_output:
            g = self.ghost.pop(block.hash, None)
            if g is not None:
                t, h, d, m = g
                self.extra[block.id] = h + 1
                st = self.st
                st["re"] += 1
                st["re_gap" + _bucket(now - t, (1e4, 6e4, 3e5, 1e6))] += 1
                st["re_hits" + _bucket(h, (1, 2, 5, 20))] += 1
                st["re_depth" + _bucket(d, (16, 64, 256, 512))] += 1
                st["re_multi%d" % m] += 1
        if s is not None and not block.is_output:
            reqs = self.sess_reqs[s]
            if block.request not in reqs:
                reqs.add(block.request)
                self.st["sess_req_n" + _bucket(len(reqs), (2, 3, 6, 21))] += 1

    def on_idle(self, block, now):
        if block.is_output:
            if now - self.short_t <= self.SW:
                self.preempted.add(block.request)
            if block.request in self.preempted:
                self.st["idle_out_tag"] += 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            self.oq.append((now, block.id, block.stamp))
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        st = self.st
        st["hit"] += 1
        if was_idle:
            self.rev[block.id] = self.rev.get(block.id, 0) + 1
        if block.is_output:
            st["hit_out"] += 1
        if block.session is not None and not block.is_output:
            k = len(self.sess_reqs.get(block.session, ()))
            st["hit_sessreqs" + _bucket(k, (2, 3, 6))] += 1
            if block.hits <= 1:
                st["hit1_sessreqs" + _bucket(k, (2, 3, 6))] += 1
                st["hit1_depth" + _bucket(block.depth, (4, 16, 64, 128, 256, 512))] += 1
        st["hit_depth" + _bucket(block.depth, (4, 16, 64, 128, 256, 512))] += 1
        st["hit_n" + _bucket(block.hits, (1, 2, 5, 20, 100))] += 1
        if was_idle and block.idle_since is not None:
            st["hit_gap" + _bucket(now - block.idle_since, (1e3, 1e4, 6e4, 3e5, 1e6))] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        st = self.st
        st["ev"] += 1
        if block.hits == 0:
            st["ev_never_hit"] += 1
        self.extra.pop(block.id, None)
        self.rev.pop(block.id, None)
        if block.is_output:
            self.oghost[block.hash] = now
        if not block.is_output:
            st["ev_prompt_depth" + _bucket(block.depth, (4, 16, 64, 128, 256, 512))] += 1
            m = int(block.session is not None and len(self.sess_reqs.get(block.session, ())) >= 2)
            h = block.hits + self.extra.get(block.id, 0)
            ghost = self.ghost
            ghost.pop(block.hash, None)
            ghost[block.hash] = (now, h, block.depth, m)
            if len(ghost) > self.GH:
                del ghost[next(iter(ghost))]
            st["evp_hits" + _bucket(block.hits, (1, 2, 5, 20))] += 1
            st["evp_multi%d" % m] += 1
            if block.idle_since is not None:
                st["ev_age" + _bucket(now - block.idle_since, (1e3, 1e4, 6e4, 3e5, 1e6))] += 1
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        oq, cut = self.oq, now - self.G
        while oq and len(victims) < n and oq[0][0] <= cut:
            _, bid, stamp = oq.popleft()
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        if len(victims) < n:
            self.st["shortfall"] += 1
            self.short_t = now
        return victims

    def stats(self):
        return dict(sorted(self.st.items()))
