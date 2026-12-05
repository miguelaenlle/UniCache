"""Frequency-aware LRU eviction, FCFS admission.

Generated-token blocks are evicted first (never reused here). Prompt blocks are
ranked, when they turn idle, by idle time plus a bonus per past reuse: a block
that has been hit before is much more likely to be hit again (shared prefixes),
so it gets to stay as if it had turned idle HIT_MS later per hit. A parent
block has at least as many hits as its children, so heads outlive tails.
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_MS = 10000.0
MAX_HITS = 4
SESS_MS = 30000.0
SHALLOW_MS = 60000.0  # shallow blocks are shared far more often than deep ones
SHALLOW_DEPTH = 512
AGE_MS = 1000.0  # a request waiting this long goes first, in arrival order


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.outputs = {}  # insertion-ordered idle output blocks
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.reorders = 0
        self.first_req = {}  # session -> first request seen
        self.multi = {}  # session -> 2 once a second request has been seen
        self.age_sum = 0.0
        self.age_n = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        first = self.first_req.setdefault(s, block.request)
        if first != block.request:
            self.multi[s] = 2

    def on_idle(self, block, now):
        if block.is_output:
            self.outputs[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = now + HIT_MS * min(block.hits, MAX_HITS)
        if block.depth < SHALLOW_DEPTH:
            key += SHALLOW_MS * (1.0 - block.depth / SHALLOW_DEPTH)
        if self.multi.get(block.session, 0) >= 2:
            key += SESS_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.outputs.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.outputs.pop(block.id, None)
        if block.idle_since is not None and not block.is_output:
            self.age_sum += now - block.idle_since
            self.age_n += 1

    def select_victims(self, n, now):
        victims = []
        for bid in self.outputs:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        self.reorders += 1
        return sorted(range(len(waiting)), key=lambda i: (
            0 if waiting[i].preempted or now - waiting[i].first_seen >= AGE_MS else 1,
            waiting[i].first_seen if now - waiting[i].first_seen >= AGE_MS
            else waiting[i].prompt_tokens - waiting[i].computed_tokens))

    def stats(self):
        return {"mean_idle_age_at_eviction_ms": self.age_sum / max(1, self.age_n),
                "orders_with_queue": self.reorders}
