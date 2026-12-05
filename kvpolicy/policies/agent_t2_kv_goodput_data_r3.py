"""Tiered eviction, ranked once when a block turns idle (smallest key first).

1. generated-token blocks: never reused.
2. prompt blocks nobody has reused, from sessions that have sent only one
   request: most such sessions never return.
3. everything else, by hit count (shared prefixes survive), then idle order.
Within a tier, ties fall back to idle order, so a request's tail goes first.
"""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.session_reqs = {}  # session -> number of distinct requests seen
        self.session_last = {}  # session -> last request id seen
        self.tiers = [0, 0, 0]
        self.clock = 0.0  # aging: key of the last tier-2 victim
        self.A = 1.5  # weight of hit count
        self.B = 2.0
        self.C = 0.3  # extra bonus per doubling of the session's requests
        self.P = 0.0  # penalty for unreused blocks of one-request sessions  # bonus for sessions that have already come back

    def key(self, block, now):
        if block.is_output:
            return (0, 0)
        hits = block.hits
        nreq = self.session_reqs.get(block.session, 1) if block.session is not None else 1
        if hits == 0 and nreq <= 1:
            self.tiers[1] += 1
            return (2, self.clock - self.P)
        v = self.A * math.log2(1 + hits)
        if nreq >= 2:
            v += self.B + self.C * math.log2(nreq / 2)
        return (2, self.clock + v)

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.session_last.get(s) != block.request:
            self.session_last[s] = block.request
            self.session_reqs[s] = self.session_reqs.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = self.key(block, now)
        self.tiers[k[0]] += 1
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                if k[0] == 2 and k[1] > self.clock:
                    self.clock = k[1]
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"idle_events_by_tier": self.tiers, "sessions": len(self.session_reqs)}
