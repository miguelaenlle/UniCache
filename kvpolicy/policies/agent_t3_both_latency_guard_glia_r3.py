"""Eviction: generated-token blocks first (never reused), then prompt blocks by idle
time, with reused blocks kept longer. Admission: first come first served."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.hit_bonus = params.get("hit_bonus", 40000)
    # ---- cache ----
    def on_idle(self, block, now):
        # output blocks first (never reused); prompt blocks by idle time, with
        # reused blocks treated as if they turned idle hit_bonus ms later
        if block.is_output:
            key = now - 1e12
        else:
            key = now + (self.hit_bonus if block.hits else 0)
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

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
