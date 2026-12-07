"""Eviction: generated-token blocks first (never reused), then prompt blocks by
time they turned idle, where blocks likely to be reused get a head start of
PROTECT_MS: blocks already hit and the first SHALLOW blocks of any prompt
(likely shared prefixes). Admission: first come first served."""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base

PROTECT_MS = 30000.0
SHALLOW = 8          # prompt blocks this shallow are protected too (likely shared prefixes)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.heap = []       # (key, seq, id) for idle prompt blocks
        self.live = {}       # id -> seq of its live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        key = now + PROTECT_MS if block.hits or block.depth < SHALLOW else now
        self.seq += 1
        self.live[block.id] = self.seq
        heapq.heappush(self.heap, (key, self.seq, block.id))

    def _forget(self, block):
        self.idle_out.pop(block.id, None)
        self.live.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._forget(block)

    def on_evicted(self, block, now):
        self._forget(block)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        heap, live = self.heap, self.live
        while heap and len(v) < n:
            _, seq, bid = heapq.heappop(heap)
            if live.get(bid) == seq:
                del live[bid]
                v.append(bid)
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
