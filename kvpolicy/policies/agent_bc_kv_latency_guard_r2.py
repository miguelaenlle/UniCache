"""Recency plus value bonus.

Output blocks go first (never reused). Prompt blocks are ranked by the time
they turned idle plus a bonus (ms) for blocks that were already reused and for
sessions that have shown more than one turn. Smallest key is evicted; ties
favour evicting deeper blocks first so prefixes stay intact.
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS = 60000.0     # per prior hit, ms
HIT_CAP = 3
MULTI_BONUS = 90000.0   # session already had >1 request...
GAP_CUT = 100000.0      # ...unless its turns come further apart than this (ms)
OUT_KEY = -1e18


def _bucket(ms):
    s, b = ms / 1000.0, 0
    while s >= 1 and b < 12:
        s /= 2
        b += 1
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.sess_req = {}     # session -> latest request id seen
        self.multi = set()
        self.last_idle = {}    # session -> when its blocks last turned idle
        self.gap = {}          # session -> mean gap between turns, ms
        self.gap_hist = {}

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        r = self.sess_req.get(s)
        if r == block.request:
            return
        self.sess_req[s] = block.request
        if r is None:
            return
        self.multi.add(s)
        t = self.last_idle.get(s)
        if t is not None:
            g = now - t
            old = self.gap.get(s)
            self.gap[s] = g if old is None else 0.5 * (old + g)
            b = _bucket(g)
            self.gap_hist[b] = self.gap_hist.get(b, 0) + 1

    def key(self, block, now):
        if block.is_output:
            return OUT_KEY
        h = min(block.hits, HIT_CAP)
        s = block.session
        if s in self.multi:
            g = self.gap.get(s)
            if g is None or g < GAP_CUT:
                h += MULTI_BONUS / HIT_BONUS
            elif h < HIT_CAP:
                h = 0  # hits are likely its own far-apart turns
        k = now + HIT_BONUS * h
        return k

    def on_idle(self, block, now):
        if block.session is not None:
            self.last_idle[block.session] = now
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), -block.depth, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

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
        return {"multi_sessions": len(self.multi), "turn_gap_log2s": self.gap_hist}
