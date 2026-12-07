"""Approximate Belady: evict the block whose next use is predicted furthest.

A session's turn gap (its blocks turning idle -> its next request computing,
which includes queueing) is learned online. A block's predicted next use is
the time it turned idle plus its session's mean gap; sessions with no gap yet
get the global mean. Blocks overdue by more than GRACE ms are evicted first,
oldest prediction first; then the block predicted to be needed last.
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

ALPHA = 0.5
GRACE = 4000.0  # ms


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.far = []  # (-due, seq, id, stamp): max-heap on due
        self.near = []  # (due, seq, id, stamp): min-heap on due
        self.idle = {}
        self.seq = 0
        self.sess_end = {}
        self.sess_req = {}
        self.gap = {}  # session -> EWMA turn gap, ms
        self.mean_gap = 5000.0
        self.c = Counter()

    def on_cached(self, block, now):
        s, r = block.session, block.request
        if self.sess_req.get(s) != r:
            self.sess_req[s] = r
            e = self.sess_end.get(s)
            if e is not None:
                g = now - e
                p = self.gap.get(s)
                self.gap[s] = g if p is None else p + ALPHA * (g - p)
                self.mean_gap += 0.05 * (g - self.mean_gap)

    def on_idle(self, block, now):
        self.sess_end[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        due = now + self.gap.get(block.session, self.mean_gap)
        heapq.heappush(self.far, (-due, self.seq, block.id, block.stamp))
        heapq.heappush(self.near, (due, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, idle = [], self.idle
        near, far = self.near, self.far
        limit = now - GRACE
        while near and len(victims) < n and near[0][0] < limit:
            _, _, bid, stamp = heapq.heappop(near)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.c["ev_overdue"] += 1
        while far and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(far)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.c["ev_far"] += 1
        # drop stale entries so the heaps stay bounded
        if len(near) > 4 * len(idle) + 1024:
            self.near = [e for e in near if idle.get(e[2]) == e[3]]
            heapq.heapify(self.near)
            self.far = [e for e in far if idle.get(e[2]) == e[3]]
            heapq.heapify(self.far)
        return victims

    def stats(self):
        d = dict(self.c)
        d["mean_gap"] = round(self.mean_gap)
        return d
