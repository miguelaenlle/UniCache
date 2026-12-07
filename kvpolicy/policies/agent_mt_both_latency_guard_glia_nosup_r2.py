"""Eviction: prompt blocks that have never been hit (and generated-token
blocks) first, then blocks that have been hit; least recently idle first
within each class.
Admission: shortest prompt first; while 8 or more requests run, prompts
over 16384 tokens are held back for their first 2 s of waiting."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    BUSY = 8  # running requests at which long prompts are held back
    LONG = 16384  # prompt tokens above which a prompt counts as long
    HOLD_MS = 2000  # a held prompt is released after this long

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = 0 if block.hits == 0 else 1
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
        idx = sorted(range(len(waiting)), key=lambda i: waiting[i].prompt_tokens)
        if running < self.BUSY:
            return idx
        # busy batch: hold long fresh prompts so their prefill lands on a lighter batch
        return [i for i in idx if waiting[i].prompt_tokens <= self.LONG
                or now - waiting[i].first_seen >= self.HOLD_MS]
