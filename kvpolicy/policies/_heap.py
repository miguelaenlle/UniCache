"""Shared machinery: rank idle blocks by a key fixed when they turn idle."""
import heapq

from kvpolicy.api import Policy as Base


class HeapPolicy(Base):
    """Evicts the idle block with the smallest `key(block, now)`.

    The key is computed when the block turns idle. Stale heap entries (the
    block was hit or evicted since) are skipped lazily.
    """

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    def key(self, block, now):
        raise NotImplementedError

    def on_idle(self, block, now):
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
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims
