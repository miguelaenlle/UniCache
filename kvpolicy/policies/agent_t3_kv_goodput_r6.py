"""Output blocks first; then a GDSF-style priority on prompt blocks.

Each idle prompt block gets key = clock + value, where clock is the key of the
last evicted block (so old entries age out) and value rewards blocks that were
already reused (shared prefixes).
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_W = 0.0     # seconds of credit per past reuse
HIT_CAP = 4
TAIL_PEN = 1000.0  # seconds of debit for a request's last prompt block
LONG_LEN = 128     # blocks; prompts this long were never reused
LONG_PEN = 1000.0
TURN_W = 30.0      # credit per extra turn seen in the session (max 2)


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
        self.clock = 0.0
        self.sess_req = {}
        self.sess_turns = {}
        self.req_first = {}   # request -> depth of first block it computed
        self.req_max = {}     # request -> deepest prompt block it computed
        self.c = Counter()
        self.evh = {}
        self.t0 = None
        self.t1 = 0

    def on_cached(self, block, now):
        if self.t0 is None:
            self.t0 = now
        self.t1 = now
        r = block.request
        if not block.is_output:
            if r not in self.req_first:
                self.req_first[r] = block.depth
            if block.depth > self.req_max.get(r, -1):
                self.req_max[r] = block.depth
        feats = self.evh.pop(block.hash, None)
        if feats is not None:
            c = self.c
            for f in feats:
                c["re_" + f] += 1
        s = block.session
        if s is not None and self.sess_req.get(s) != r:
            self.sess_req[s] = r
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1

    def key(self, block, now):
        if block.is_output:
            return -1e18
        v = HIT_W * min(block.hits, HIT_CAP)
        mx = self.req_max.get(block.request, block.depth)
        if block.depth >= mx:
            v -= TAIL_PEN       # last prompt block: almost never reused
        if mx + 1 >= LONG_LEN:
            v -= LONG_PEN
        t = self.sess_turns.get(block.session, 0)
        if t >= 2:
            v += TURN_W * min(t - 1, 2)
        return max(self.clock, now / 1000.0) + v

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output:
            return
        r = block.request
        first = self.req_first.get(r, 0)
        mx = self.req_max.get(r, block.depth)
        feats = (
            "all",
            "shared%d" % (first > 0),
            "len%d" % bucket(mx + 1, (16, 32, 64, 128)),
            "pos%d" % bucket((block.depth + 1) / (mx + 1), (0.25, 0.5, 0.75, 0.999)),
            "age%d" % bucket((now - block.cached_at) / 1000, (10, 30, 60, 120, 300)),
            "idle%d" % bucket((now - block.idle_since) / 1000, (10, 30, 60, 120, 300)),
            "hits%d" % min(block.hits, 2),
            "turns%d" % min(self.sess_turns.get(block.session, 0), 3),
        )
        c = self.c
        for f in feats:
            c["ev_" + f] += 1
        self.evh[block.hash] = feats

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                if k > self.clock:
                    self.clock = k
        return victims

    def stats(self):
        c = self.c
        rate = {}
        for k, v in c.items():
            if k.startswith("ev_"):
                f = k[3:]
                rate[f] = "%d/%d=%.2f" % (c["re_" + f], v, c["re_" + f] / v)
        return {"rate": dict(sorted(rate.items())),
                "duration_s": (self.t1 - (self.t0 or 0)) / 1000}
