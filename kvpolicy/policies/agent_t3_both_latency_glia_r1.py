"""Eviction: generated-token blocks first (never reused), then prompt blocks in
least-recently-idle order, with a bonus for blocks that were hit before.
Admission: arrival order, with follow-up turns of a session treated as if they
arrived 600 ms later (their outputs run longer than first turns)."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_MS = 20000.0         # eviction delay per log2(1+hits)
FOLLOWUP_DELAY_MS = 600.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # insertion-ordered: oldest idle first
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.sessions = set()
        self.followup_reqs = set()
        self.seen = set()

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        key = now  # ties: the seq order (a request's tail before its head)
        if block.hits:
            key += HIT_MS * math.log2(1 + block.hits)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                if w.session in self.sessions:
                    self.followup_reqs.add(w.request)
                self.sessions.add(w.session)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        keys = [(w.first_seen + (FOLLOWUP_DELAY_MS if w.request in self.followup_reqs else 0.0), i)
                for i, w in enumerate(waiting)]
        keys.sort()
        return [i for _, i in keys]
