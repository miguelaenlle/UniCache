"""Eviction: idle blocks by idle time, where a block that has been reused counts as
idle HIT_BONUS ms later (shared prefixes stay).
Admission: preempted first, then shortest prompt first, aged by arrival time."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS = 20000.0  # ms
MS_PER_TOKEN = 1.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        key = now + (HIT_BONUS if block.hits else 0.0)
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
        # shortest prompt first, aged: a token of prompt counts as MS_PER_TOKEN of waiting
        return sorted(range(len(waiting)), key=lambda i: (
            not waiting[i].preempted,
            waiting[i].first_seen + MS_PER_TOKEN * waiting[i].prompt_tokens))
