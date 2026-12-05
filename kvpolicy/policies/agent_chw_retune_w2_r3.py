"""Eviction: generated-token blocks first, then least recently idle.
Admission: shortest prompt first, with aging so long prompts are not starved."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    DEADLINE_MS = 1_100_000.0  # past this wait a request is served in arrival order

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (0 if block.is_output else 1, self.seq, block.id, block.stamp))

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
        # requests that have waited past the deadline go first, oldest first;
        # the rest shortest prompt first
        cut = now - self.DEADLINE_MS
        keys = [(0, w.first_seen) if w.first_seen < cut else (1, w.prompt_tokens)
                for w in waiting]
        return sorted(range(len(waiting)), key=lambda i: keys[i])
