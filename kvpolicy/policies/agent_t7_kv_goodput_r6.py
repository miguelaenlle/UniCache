"""LRU shifted by a predicted time-to-next-turn, with dead blocks first.

Dead blocks: generated-token blocks (never reused), and prompt blocks of a
session that its next request did not reuse (the prompt diverged from them,
so later turns will not reach them either).

Other idle blocks are evicted in order of idle_since - A * G, where G is the
predicted gap before the session's next turn. G is learned online as the mean
observed gap per (output-length bucket, turn bucket) of the request that
just ended. In this workload requests with two or more output blocks are
followed by ~130 s pauses versus ~20 s otherwise."""
import heapq
from collections import Counter
from itertools import islice

from kvpolicy.api import Policy as Base

A = 0.3
SHARED = 0.0   # ms of extra life for blocks shared across sessions
PRIOR = 20000.0
GAP_CAP = 300000.0


def lb(x, cap):
    b = 0
    while x > 0 and b < cap:
        x >>= 1
        b += 1
    return b


class Sess:
    __slots__ = ("end", "outs", "turn", "cell")

    def __init__(self):
        self.end = None
        self.outs = 0
        self.turn = 0
        self.cell = None


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.junk = {}
        self.sess_idle = {}  # session -> {block id: None} of its idle prompt blocks
        self.last_req = {}   # session -> latest request seen computing blocks
        self.sess = {}
        self.gsum = Counter()
        self.gcnt = Counter()
        self.n_shared = 0

    def _sess(self, s):
        x = self.sess.get(s)
        if x is None:
            x = self.sess[s] = Sess()
        return x

    def _predict(self, cell):
        c = self.gcnt[cell]
        return (self.gsum[cell] + PRIOR * 5) / (c + 5)

    def on_cached(self, block, now):
        s = block.session
        x = self._sess(s)
        if block.is_output:
            x.outs += 1
            return
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            if x.end is not None and x.cell is not None:
                self.gsum[x.cell] += min(now - x.end, GAP_CAP)
                self.gcnt[x.cell] += 1
            x.turn += 1
            x.outs = 0
            x.cell = None
            left = self.sess_idle.pop(s, None)
            if left:
                for bid in left:
                    if self.idle.pop(bid, None) is not None:
                        self.junk[bid] = None

    def on_idle(self, block, now):
        if block.is_output:
            self.junk[block.id] = None
            return
        s = block.session
        x = self._sess(s)
        if x.cell is None:
            x.cell = (lb(x.outs, 2), lb(x.turn, 4))
        x.end = now
        if block.hits >= x.turn:
            # reused by other sessions too: the owner's pause says nothing
            key = now + SHARED
            self.n_shared += 1
        else:
            key = now - A * self._predict(x.cell)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))
        d = self.sess_idle.get(s)
        if d is None:
            d = self.sess_idle[s] = {}
        d[block.id] = None

    def _drop(self, block):
        self.idle.pop(block.id, None)
        self.junk.pop(block.id, None)
        d = self.sess_idle.get(block.session)
        if d is not None:
            d.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)

    def select_victims(self, n, now):
        victims = list(islice(self.junk, n))
        for bid in victims:
            del self.junk[bid]
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        d = {"%d,%d" % k: [self.gcnt[k], round(self._predict(k))]
             for k in sorted(self.gcnt)}
        d["shared_idles"] = self.n_shared
        return d
