"""Hit-protected LRU eviction + shortest-prompt-first admission.

Eviction key = time the block turned idle + BONUS if it was ever hit, so
blocks that have proved reusable outlive never-hit blocks by BONUS ms."""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MS = 60_000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = now + (BONUS_MS if block.hits else 0.0)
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
        return sorted(range(len(waiting)), key=lambda i: waiting[i].prompt_tokens)

    def stats(self):
        return {}
