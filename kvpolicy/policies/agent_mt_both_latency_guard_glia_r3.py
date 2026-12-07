"""Eviction: LRU where a prompt block counts as idle HIT_BONUS_MS later per
past hit (blocks never reused go first).
Admission: shortest prompt first, with aging (each prompt token counts as
PROMPT_MS of waiting).
"""
import heapq

from kvpolicy.api import Policy as Base

PROMPT_MS = 1.0         # admission: each prompt token counts as this much waiting
HIT_BONUS_MS = 60000.0  # a reused block is kept as if it went idle this much later per hit


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = now + HIT_BONUS_MS * block.hits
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
        keys = sorted((PROMPT_MS * w.prompt_tokens - (now - w.first_seen), i)
                      for i, w in enumerate(waiting))
        return [i for _, i in keys]
