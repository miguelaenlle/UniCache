"""Evict dead blocks first, then by an adjusted idle time.

A block is dead when its session has started a newer request that did not
reuse it (reuse is by prefix, so the new request will never want it), or when
it holds generated tokens. Live blocks are ranked once, when they turn idle,
by idle time shifted by depth and by how many turns the session has had."""
import heapq
import math
import random
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

DEPTH_MS = 0.0      # ms of extra protection per block of depth
TURN_MS = 3000.0
SESSION_RAND_MS = 0.0   # fixed random protection per session (anti-thrash)
GAP_MS = 0.0
SIZE_MS = 0.0
LONG_OUT_BLOCKS = 2   # a reply this long is usually followed by a long pause
LONG_OUT_MS = 30000.0
HIT_MS = 0.0    # ms of extra protection per log(1 + hits); prefix-safe   # ms of extra protection per log of the request's prompt blocks    # ms of less protection per log of the session's usual gap
GAP_EMA = 0.3
LOG_MEDIAN_GAP = math.log(12000.0)     # ms of extra protection per log(turns)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.dead = {}          # id -> None, evicted first
        self.heap = []
        self.live = {}          # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_idle = defaultdict(dict)  # session -> {id: request}
        self.block_sess = {}
        self.last_req = {}      # session -> latest request
        self.turns = defaultdict(int)
        self.last_end = {}      # session -> when its last block turned idle
        self.lgap = {}          # session -> EMA of log idle-to-next-request gap
        self.req_len = {}       # request -> deepest prompt block it cached + 1
        self.req_new = defaultdict(int)
        self.req_out = defaultdict(int)
        self.obs = []
        self.sess_rand = {}
        self.rng = random.Random(12345)

    def stats(self):
        out = {}
        for i, name, edges in ((0, "new", (0, 2, 5, 10, 20, 50, 1e9)),
                               (1, "out", (0, 1, 2, 4, 1e9)),
                               (2, "len", (0, 32, 64, 128, 256, 1e9)),
                               (3, "turn", (0, 2, 3, 6, 11, 21, 41, 1e9))):
            for lo, hi in zip(edges, edges[1:]):
                g = sorted(o[4] for o in self.obs if lo <= o[i] < hi)
                if g:
                    out["%s_%d" % (name, lo)] = [len(g), round(g[len(g) // 4]),
                                                 round(g[len(g) // 2]), round(g[3 * len(g) // 4])]
        return out

    def on_cached(self, block, now):
        r = block.request
        if not block.is_output:
            if block.depth >= self.req_len.get(r, 0):
                self.req_len[r] = block.depth + 1
            self.req_new[r] += 1
        else:
            self.req_out[r] += 1
        s = block.session
        if s is None or self.last_req.get(s) == block.request:
            return
        prev = self.last_req.get(s)
        self.last_req[s] = block.request
        self.turns[s] += 1
        le = self.last_end.get(s)
        if le is not None:
            self.obs.append((self.req_new[prev], self.req_out[prev],
                             self.req_len.get(prev, 0), self.turns[s], now - le))
            lg = math.log(max(now - le, 100.0))
            self.lgap[s] = self.lgap.get(s, lg) * (1 - GAP_EMA) + lg * GAP_EMA
        si = self.sess_idle.get(s)
        if si:
            for bid, req in si.items():
                if req != block.request and bid in self.live:
                    del self.live[bid]
                    self.dead[bid] = None

    def on_idle(self, block, now):
        s = block.session
        if block.is_output:
            self.dead[block.id] = None
        else:
            key = now + DEPTH_MS * block.depth
            n_blocks = self.req_len.setdefault(block.request, block.depth + 1)
            key += SIZE_MS * math.log(n_blocks) + HIT_MS * math.log(1 + block.hits)
            if s is not None:
                key += TURN_MS * math.log(self.turns[s] + 1)
                rb = self.sess_rand.get(s)
                if rb is None:
                    rb = self.sess_rand[s] = self.rng.random() * SESSION_RAND_MS
                key += rb
                if self.req_out[self.last_req.get(s)] >= LONG_OUT_BLOCKS:
                    key -= LONG_OUT_MS
                key -= GAP_MS * (self.lgap.get(s, LOG_MEDIAN_GAP) - LOG_MEDIAN_GAP)
                self.last_end[s] = now
            self.seq += 1
            self.live[block.id] = block.stamp
            heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))
        if s is not None:
            self.sess_idle[s][block.id] = block.request
            self.block_sess[block.id] = s

    def _drop(self, bid):
        self.live.pop(bid, None)
        self.dead.pop(bid, None)
        s = self.block_sess.pop(bid, None)
        if s is not None:
            si = self.sess_idle[s]
            si.pop(bid, None)
            if not si:
                del self.sess_idle[s]

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        v = list(islice(self.dead, n))
        for bid in v:
            del self.dead[bid]
        heap, live = self.heap, self.live
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                v.append(bid)
        return v
