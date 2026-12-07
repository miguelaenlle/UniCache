"""LRU with a graded hit bonus; FCFS admission.

Key (smallest evicted first) = time the block turned idle + BONUS_MS * min(hits, CAP).
A prefix's parent has at least its child's hits, so the bonus never strands a child.
"""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MS = 120e3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    def on_idle(self, block, now):
        self.seq += 1
        key = now + BONUS_MS * block.hits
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
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims

    def order(self, waiting, running, now):
        return list(range(len(waiting)))
