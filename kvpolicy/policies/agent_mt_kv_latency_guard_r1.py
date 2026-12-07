"""Generated-token blocks first; then prompt blocks ranked by when they went
idle, credited extra time per doubling of how often their prefix was used.

Output blocks are never reused here. Usage counts hits while cached plus
earlier times the same prefix hash was computed (a bounded ghost table), so a
prefix that keeps coming back after eviction is recognised as shared.
Each block is ranked once, when it turns idle; selection pops a heap.
"""
import heapq
import math
from collections import OrderedDict

from kvpolicy.api import Policy as Base

CREDIT_MS = 180000.0  # credit per doubling of uses
MAX_DOUBLINGS = 3.0   # cap, so a prefix that falls out of use ages out
GHOST_MAX = 400000# evicted prefix hashes remembered


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}              # id -> stamp of the live heap entry
        self.seq = 0
        self.ghost = OrderedDict()  # evicted hash -> uses
        self.prior = {}             # cached block id -> uses of earlier copies
        self.n_ghost_hits = 0

    def on_cached(self, block, now):
        if block.is_output:
            return
        uses = self.ghost.pop(block.hash, None)
        if uses is not None:
            self.prior[block.id] = uses
            self.n_ghost_hits += 1

    def key(self, block, now):
        if block.is_output:
            return -1e18
        uses = block.hits + self.prior.get(block.id, 0)
        if uses:
            return now + CREDIT_MS * min(math.log2(1 + uses), MAX_DOUBLINGS)
        return now

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        prior = self.prior.pop(block.id, 0)
        if block.is_output:
            return
        ghost = self.ghost
        ghost[block.hash] = prior + block.hits + 1
        if len(ghost) > GHOST_MAX:
            ghost.popitem(last=False)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims

    def stats(self):
        return {"ghost_hits": self.n_ghost_hits, "heap": len(self.heap)}
