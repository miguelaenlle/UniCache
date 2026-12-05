"""Output blocks first; prompt blocks ranked by idle time plus reuse bonuses.

Key (smallest evicted first) is fixed when a block turns idle:
    idle_since
    + HIT_MS * min(hits, HIT_CAP)            shared by other requests
    + GHOST_MS * min(recomputes, GHOST_CAP)  evicted before and needed again
    + SESS_MS  if its session has had >= 3 turns
    - DEEP_MS  if depth >= DEEP blocks
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_MS = 15000.0
HIT_CAP = 3
GHOST_MS = 0.0
GHOST_CAP = 2
GHOST_MAX = 60000  # evicted hashes remembered
SESS_MS = 40000.0
DEEP = 96
DEEP_MS = 30000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.req_seen = set()
        self.sess_turns = Counter()
        self.ghost = {}  # hash -> times recomputed so far, insertion-ordered
        self.recomp = {}  # cached hash -> times recomputed
        self.c = Counter()

    def on_cached(self, block, now):
        if not block.is_output:
            g = self.ghost.pop(block.hash, None)
            if g is not None:
                self.recomp[block.hash] = g + 1
                self.c["recomputed"] += 1
        r = block.request
        if r not in self.req_seen:
            self.req_seen.add(r)
            if block.session is not None:
                self.sess_turns[block.session] += 1

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_MS * min(block.hits, HIT_CAP)
        g = self.recomp.get(block.hash)
        if g:
            k += GHOST_MS * min(g, GHOST_CAP)
        if block.session is not None and self.sess_turns[block.session] >= 3:
            k += SESS_MS
        if block.depth >= DEEP:
            k -= DEEP_MS
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output:
            return
        ghost = self.ghost
        ghost[block.hash] = self.recomp.pop(block.hash, 0)
        if len(ghost) > GHOST_MAX:
            del ghost[next(iter(ghost))]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return dict(self.c)
