"""Output blocks first; prompt blocks by recency plus bonuses for likely reuse.

A prompt block's priority is the time it turned idle, plus BONUS_MS per use
(hits in this life, plus uses remembered from earlier lives of the same
prefix hash, capped), plus SESSION_MS if its session has already sent more
than one request: a session that came back once tends to come back again,
and its next prompt starts with this one.

A ghost table remembers the hashes of recently evicted prompt blocks, so a
prefix that is recomputed after eviction is recognised as reusable even
though its fresh copy has no hits yet.
"""
import heapq
from collections import OrderedDict

from kvpolicy.api import Policy as Base

BONUS_MS = 120_000.0
MAX_HITS = 4
SESSION_MS = 600_000.0
GHOST_MAX = 200_000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.last_req = {}  # session -> last request seen
        self.turns = {}  # session -> requests seen
        self.ghost = OrderedDict()  # evicted prompt hash -> uses so far
        self.prior = {}  # block id -> uses inherited from the ghost table

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        uses = block.hits + self.prior.get(block.id, 0)
        k = now + BONUS_MS * min(uses, MAX_HITS)
        k += SESSION_MS * min(self.turns.get(block.session, 1) - 1, 3)
        return (1, k)

    def on_cached(self, block, now):
        if block.is_output:
            return
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1
        uses = self.ghost.pop(block.hash, None)
        if uses is not None:
            self.prior[block.id] = uses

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
        # This copy was used hits times; being recomputed later is one more use.
        self.ghost[block.hash] = block.hits + self.prior.pop(block.id, 0) + 1
        if len(self.ghost) > GHOST_MAX:
            self.ghost.popitem(last=False)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims
