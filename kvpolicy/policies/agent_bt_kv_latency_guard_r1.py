"""Recency score with credit for reuse and for shallow depth.

Each idle prompt block is ranked once, when it turns idle, by
    idle time + HIT_MS * min(hits, 3) - DEPTH_MS * depth
and the smallest score is evicted first. Output blocks always go first:
follow-up prompts never contain generated text.
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_MS = 0.0
DEPTH_MS = 50.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    def on_idle(self, block, now):
        if block.is_output:
            key = -1e18
        else:
            key = now + HIT_MS * min(block.hits, 3) - DEPTH_MS * block.depth
        self.seq += 1
        self.idle[block.id] = block.stamp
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
