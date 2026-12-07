"""Joint policy: eviction evicts output blocks first, then LRU with a bonus
for reused blocks; admission is shortest prompt first."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 60000.0  # each reuse makes a block count as this much more recent
HIT_CAP = 4  # reuses counted (no cap: +17 ms, submission 28)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            tier, k = 0, block.idle_since
        else:
            tier, k = 1, block.idle_since + HIT_BONUS_MS * min(block.hits, HIT_CAP)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (tier, k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        # shortest prompt first
        return sorted(range(len(waiting)), key=lambda i: waiting[i].prompt_tokens)
