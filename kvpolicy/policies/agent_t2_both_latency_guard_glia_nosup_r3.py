"""Joint policy (= submission 15 tiers; tier 2 weighted by how much a block is used).

Eviction, in tiers:
  0. output blocks (never reused), oldest idle first;
  1. prompt blocks never hit, of sessions that have had only one request
     (only ~14% of sessions ever send a second request), oldest idle first;
  2. all other prompt blocks, earliest deadline first. A block's deadline is
     the time it turned idle plus BASE_TTL_MS x w, where
     w = 1 + log2(max(requests in its session, hits + 1)), capped at MAX_W.
     Sessions that have sent more requests are more likely to send another
     (>=10 requests: 48 of 53 reach 20) and have longer prompts, so their
     misses cost more; a prefix hit by many requests is shared and likewise
     worth keeping.
Admission: first come first served while all 32 slots are full. With free
slots the head can only be blocked by cache space or the token budget, so
waiting requests are tried by estimated uncached prompt tokens minus an
ageing credit.
"""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

MAX_RUNNING = 32
AGE_TOKENS_PER_MS = 2.0     # 1 s of waiting offsets 2,000 uncached tokens
BASE_TTL_MS = 30000.0
MAX_W = 5.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {})                # tiers 0-1: insertion-ordered idle ids
        self.where = {}                      # block id -> tier
        self.heap = []                       # tier 2: (deadline, seq, id, stamp)
        self.live = {}                       # tier-2 id -> stamp of live heap entry
        self.seq = 0
        self.sess_reqs = defaultdict(set)    # session -> requests seen

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None:
            self.sess_reqs[block.session].add(block.request)

    def on_idle(self, block, now):
        nreq = len(self.sess_reqs.get(block.session, ()))
        if block.is_output:
            t = 0
        elif block.hits == 0 and nreq <= 1:
            t = 1
        else:
            w = 1.0 + math.log2(max(nreq, block.hits + 1, 1))
            self.seq += 1
            self.live[block.id] = block.stamp
            heapq.heappush(self.heap, (now + BASE_TTL_MS * w, self.seq, block.id, block.stamp))
            self.where[block.id] = 2
            return
        self.tiers[t][block.id] = None
        self.where[block.id] = t

    def _drop(self, bid):
        t = self.where.pop(bid, None)
        if t == 2:
            self.live.pop(bid, None)
        elif t is not None:
            self.tiers[t].pop(bid, None)
        return t

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims = []
        for tier in self.tiers:
            for bid in tier:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        heap, live = self.heap, self.live
        chosen = set()
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp and bid not in chosen:
                chosen.add(bid)
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        n = len(waiting)
        if running >= MAX_RUNNING or n < 2:
            return list(range(n))
        def key(i):
            w = waiting[i]
            return (w.prompt_tokens - AGE_TOKENS_PER_MS * (now - w.first_seen), i)

        return sorted(range(n), key=key)
