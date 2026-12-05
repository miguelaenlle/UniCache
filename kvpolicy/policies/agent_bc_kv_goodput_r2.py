"""Learned reuse-probability LRU.

Each idle block gets key = idle time (s) + A * P(reuse within W s | class), and
the smallest key goes first. Generated-token blocks are never reused and go
first.

The class of a block combines how often it has been hit, its depth, and the
state of its session (the gap before the session's latest request: sessions
that came back fast tend to come back fast again). P is learned online and is
not biased by our own evictions: a block counts as reused if, within W s of
turning idle, it is either hit or recomputed (the same prefix hash is cached
again after we evicted it).

Blocks of one request turn idle tail first, so ties keep vLLM's tail-before-head
order.
"""
import heapq
from collections import deque

from kvpolicy.api import Policy as Base

A = 600.0
W = 20000.0                       # ms
GAP_EDGES = (15.0, 40.0, 100.0, 300.0, 900.0)  # s; session state 0 = no earlier gap
NSTATE = len(GAP_EDGES) + 2
DEPTH_EDGES = (8, 64, 256)
NDEPTH = len(DEPTH_EDGES) + 1
NHIT = 4
PRIOR_N, PRIOR_P = 20.0, 0.1


def bucket(x, edges):
    for i, e in enumerate(edges):
        if x < e:
            return i
    return len(edges)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.last_req = None
        self.sess = {}       # session -> [current request, state, last idle ms]
        n = NHIT * NSTATE * NDEPTH
        self.den = [0] * n   # idle periods per class
        self.num = [0] * n   # ... followed by reuse within W
        self.pending = {}    # hash -> (class, idle ms)
        self.fifo = deque()  # (idle ms, hash), for expiring `pending`
        self.prev_depth, self.prev_key = -2, 0.0

    def p(self, c):
        return (self.num[c] + PRIOR_N * PRIOR_P) / (self.den[c] + PRIOR_N)

    def reused(self, h, now):
        e = self.pending.pop(h, None)
        if e is not None and now - e[1] < W:
            self.num[e[0]] += 1

    def on_cached(self, block, now):
        if block.is_output:
            return
        self.reused(block.hash, now)
        r = block.request
        if r == self.last_req:
            return
        self.last_req = r
        s = block.session
        if s is None:
            return
        st = self.sess.get(s)
        if st is None:
            self.sess[s] = [r, 0, None]
        elif st[0] != r:
            st[0] = r
            st[1] = 0 if st[2] is None else 1 + bucket((now - st[2]) / 1000.0, GAP_EDGES)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = -1e18 + now
        else:
            state = 0
            s = block.session
            if s is not None:
                st = self.sess.get(s)
                if st is not None:
                    if st[0] == block.request:
                        st[2] = now
                    state = st[1]
            c = (min(block.hits, NHIT - 1) * NSTATE + state) * NDEPTH + bucket(block.depth, DEPTH_EDGES)
            self.den[c] += 1
            self.pending[block.hash] = (c, now)
            fifo = self.fifo
            fifo.append((now, block.hash))
            while fifo and now - fifo[0][0] >= W:
                t, h = fifo.popleft()
                e = self.pending.get(h)
                if e is not None and e[1] == t:
                    del self.pending[h]
            k = now / 1000.0 + A * self.p(c)
            # a request releases its blocks tail to head: never rank a block
            # below the one after it, or evicting it strands its successors
            if block.depth == self.prev_depth - 1 and k < self.prev_key:
                k = self.prev_key
            self.prev_depth, self.prev_key = block.depth, k
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle:
            self.reused(block.hash, now)

    def on_evicted(self, block, now):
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
        out = {}
        for h in range(NHIT):
            for s in range(NSTATE):
                for d in range(NDEPTH):
                    c = (h * NSTATE + s) * NDEPTH + d
                    if self.den[c]:
                        out["h%d s%d d%d" % (h, s, d)] = [self.den[c], round(self.p(c), 3)]
        return out
