"""Least recently used, adjusted by what each session's history says:

- generated-token blocks go first: they are never reused;
- then prompt blocks of a session's first turn that no other request has
  reused: in this traffic two thirds of sessions never send a second turn,
  while a session that has sent two almost always sends more;
- the rest in LRU order, with each block's idle time moved earlier by half
  its session's typical gap between turns, so slow sessions leave first.
"""
import heapq

from kvpolicy.api import Policy as Base

FIRST_TURN_PENALTY = 1e12   # ms moved earlier in the LRU order
GAP_WEIGHT = 0.5          # later turns: move earlier by this * typical gap
SLOW_GAP = 35000.0       # sessions whose typical gap exceeds this...
SLOW_PENALTY = 1e11         # ...go right after first turns
GAP0 = 13000.0             # prior gap (ms)
ALPHA = 0.5                 # EWMA weight for gaps
IDLE_GAP = True             # gap = end of previous turn -> start of next


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}    # id -> stamp of the live heap entry
        self.seq = 0
        self.req = {}     # session -> latest request
        self.turns = {}   # session -> requests seen
        self.start = {}   # session -> time its latest request was first seen
        self.end = {}     # session -> time its prompt blocks last turned idle
        self.gap = {}     # session -> EWMA gap between turns

    def on_cached(self, block, now):
        s = block.session
        if self.req.get(s) != block.request:
            self.req[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1
            ref = self.end.get(s) if IDLE_GAP else self.start.get(s)
            if ref is not None:
                g = now - ref
                old = self.gap.get(s)
                self.gap[s] = g if old is None else old + ALPHA * (g - old)
            self.start[s] = now

    def key(self, block, now):
        if block.is_output:
            return -1e18
        s = block.session
        if block.hits == 0 and self.turns.get(s, 1) <= 1:
            return now - FIRST_TURN_PENALTY
        g = self.gap.get(s, GAP0)
        if g > SLOW_GAP:
            return now - SLOW_PENALTY
        return now - GAP_WEIGHT * g

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if not block.is_output:
            self.end[block.session] = now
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
