"""Output blocks first, then LRU, with blocks of long answers aged early.

A request that generated a long answer is usually followed by a long pause
before its session's next turn (median over a minute, against ~12 s after a
short answer). Its blocks are ranked as if they went idle SHIFT ms earlier.
Within one release, the tail goes before the head.
"""
import heapq

from kvpolicy.api import Policy as Base

LONG_OUT = 3    # output blocks that make an answer "long"
SHIFT = 1e7       # ms


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.outc = {}     # request -> output blocks cached
        self.run_t, self.run_d, self.run_k = None, 0, 0.0

    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            self.outc[r] = self.outc.get(r, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18
        else:
            # a request releases its blocks tail to head in one burst; the
            # first of them was computed by that request
            d = block.depth
            if now != self.run_t or d >= self.run_d:
                long = self.outc.pop(block.request, 0) >= LONG_OUT
                self.run_k = now - SHIFT if long else now
            self.run_t, self.run_d = now, d
            key = self.run_k
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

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
