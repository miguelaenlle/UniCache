"""Output blocks first; prompt blocks LRU with bonuses for proven reuse.

A prompt block's eviction key is the time it turned idle plus a bonus for
the hits it has had (shared prefixes) and for its session having already
sent a follow-up request. Keys never favour depth, so within a prompt the
tail still leaves before the head.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


def _bucket(g):
    b = 0
    while g > 1000 and b < 8:
        g /= 4
        b += 1
    return b


class Policy(Base):
    HIT_BONUS = 60000.0
    HIT_CAP = 4
    FAST_GAP, FAST_B = 64000.0, 100000.0
    MID_GAP, MID_B = 256000.0, 40000.0
    SLOW_B = -120000.0

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_n = defaultdict(int)  # requests seen per session
        self.sess_last = {}  # session -> latest request id
        self.sess_end = {}  # session -> time latest request's blocks went idle
        self.sess_gap = {}  # session -> last observed gap between turns
        self.st = defaultdict(int)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + self.HIT_BONUS * min(block.hits, self.HIT_CAP)
        gap = self.sess_gap.get(block.session)
        if gap is not None:
            if gap < self.FAST_GAP:
                k += self.FAST_B
            elif gap < self.MID_GAP:
                k += self.MID_B
            else:
                k += self.SLOW_B
        return k

    def on_cached(self, block, now):
        s = block.session
        if s is None or self.sess_last.get(s) == block.request:
            return
        self.sess_last[s] = block.request
        self.sess_n[s] += 1
        end = self.sess_end.pop(s, None)
        if end is not None:
            gap = now - end
            prev = self.sess_gap.get(s)
            b = _bucket(gap)
            self.st["gap_b%d" % b] += 1
            if prev is not None:
                self.st["gap_prev%d_now%d" % (_bucket(prev), b)] += 1
            self.sess_gap[s] = gap

    def on_idle(self, block, now):
        s = block.session
        if s is not None and not block.is_output and self.sess_last.get(s) == block.request:
            self.sess_end[s] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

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
        return dict(sorted(self.st.items()))
