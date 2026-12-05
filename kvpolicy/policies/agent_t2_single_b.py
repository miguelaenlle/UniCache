"""Evict by expected reuse class, LRU-like within a class.

Most sessions never send a second turn, but a session that has sent two
usually keeps going. Output blocks are never reused.
  class 0: generated-token blocks
  class 1: prompt blocks of a one-request session, never hit
           (large first prompts first: they rarely get a second turn)
  class 2: everything else, ranked by idle time minus GAP_MULT * the
           session's usual gap between turns
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

SMALL_FIRST = 8  # blocks: short first prompts usually get a second turn
GAP_MULT = 1.0
GAP_CAP = 120000.0  # ms


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = defaultdict(set)
        self.first_len = defaultdict(int)  # session -> blocks cached by turn 1
        self.last_idle = {}  # session -> when its latest prompt block turned idle
        self.gap = {}  # session -> smoothed gap between turns, ms

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        reqs = self.sess_reqs[s]
        if block.request not in reqs:
            reqs.add(block.request)
            li = self.last_idle.get(s)
            if li is not None:
                g = now - li
                old = self.gap.get(s)
                self.gap[s] = g if old is None else 0.5 * (old + g)
        if len(reqs) == 1 and not block.is_output:
            self.first_len[s] += 1

    def key(self, block, now):
        if block.is_output:
            return (0, 0, 0)
        s = block.session
        if block.hits == 0 and len(self.sess_reqs.get(s, ())) <= 1:
            n = self.first_len.get(s, 0)
            return (1, 0 if n >= 32 else 1 if n >= SMALL_FIRST else 2, now)
        return (2, 0, now - GAP_MULT * min(self.gap.get(s, 0.0), GAP_CAP))

    def on_idle(self, block, now):
        if not block.is_output and block.session is not None:
            self.last_idle[block.session] = now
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
