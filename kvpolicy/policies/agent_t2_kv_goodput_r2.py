"""LRU with a reuse-likelihood offset.

Each idle block is ranked by the time it turned idle plus a credit fixed at
that moment; the smallest key is evicted first.
  - output blocks are never reused: evicted before anything else;
  - prompt blocks of single-request sessions: no credit (only ~14% of such
    sessions send another request), unless another request already reused
    them (a shared prefix);
  - prompt blocks of sessions with 2+ requests (~80% continue): TURN_BONUS;
  - reused blocks get a credit growing with log2(hits). Along a prompt, hits
    fall with depth, so a session loses its tail first and keeps its long
    prefix, whose loss would cost a large recompute and stall the queue.
"""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

TURN_BONUS = 60000.0  # ms, for blocks of sessions with 2+ requests
MULTI_HIT_BONUS = 45000.0# ms, extra for their already-reused prefix
HIT_BONUS = 60000.0  # ms, for reused blocks of single-request sessions
HIT_LOG = 1.0  # hit credits grow by this many units per doubling of hits


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.turns = {}  # session -> number of requests seen
        self.last_req = {}  # session -> latest request id
        self.st = Counter()

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1

    def key(self, block, now):
        if block.is_output:
            return -1e15 + now
        k = now
        hits = block.hits
        if block.session is not None and self.turns.get(block.session, 0) >= 2:
            k += TURN_BONUS
            if hits:
                k += MULTI_HIT_BONUS * (1.0 + HIT_LOG * math.log2(hits))
        elif hits:
            k += HIT_BONUS * (1.0 + HIT_LOG * math.log2(hits))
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
            self.st["ev_out"] += 1
        elif self.turns.get(block.session, 0) >= 2:
            self.st["ev_multi_hit" if block.hits else "ev_multi_tail"] += 1
        else:
            self.st["ev_t1_hit" if block.hits else "ev_t1"] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims

    def stats(self):
        r = dict(self.st)
        r["sessions"] = len(self.turns)
        r["multi_turn_sessions"] = sum(1 for t in self.turns.values() if t >= 2)
        return r
