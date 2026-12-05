"""Joint policy: LRU eviction where blocks reused before get BONUS_MS of extra
life, and generated-token blocks (never reused) lose OUT_PENALTY_MS; FCFS
admission."""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MS = 0.0
OUT_PENALTY_MS = 2000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        k = now
        if block.is_output:
            k -= OUT_PENALTY_MS
        elif block.hits > 0:
            k += BONUS_MS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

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
