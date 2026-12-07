"""Joint policy: session-aware eviction plus shortest-uncached-work-first admission
with an age guard that protects the tail of time to first token.

Eviction tiers, each least recently idle first:
  1. generated-token blocks (never reused here)
  2. "cold" prompt blocks: never hit, from a session that has sent only one
     request (most such sessions never return, and nobody else shares them)
  3. everything else (blocks shared across sessions, multi-turn sessions)
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE_MS = 35000.0
    AGE_W = 0.3     # uncached tokens of priority credited per ms waited   # requests waiting longer than this go first, in arrival order
    COLD_DEEP = False  # within the cold tier, evict the deepest blocks first

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}    # idle generated-token blocks
        self.cold = {}        # id -> stamp of idle cold prompt blocks
        self.cold_heap = []   # (-depth, seq, id, stamp) when COLD_DEEP
        self.idle = {}        # other idle prompt blocks, oldest idle first
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks present
        self.sess_last = {}                  # session -> last request seen computing blocks
        self.sess_reqs = defaultdict(int)    # session -> requests seen
        self.n_cold = 0
        self.n_aged = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_reqs[s] += 1
        if not block.is_output:
            self.sess_blocks[s] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        elif block.hits == 0 and self.sess_reqs.get(block.session, 1) <= 1:
            self.cold[block.id] = block.stamp
            if self.COLD_DEEP:
                self.seq += 1
                heapq.heappush(self.cold_heap, (-block.depth, self.seq, block.id, block.stamp))
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        if self.COLD_DEEP:
            heap, cold = self.cold_heap, self.cold
            while heap and len(victims) < n:
                _, _, bid, stamp = heapq.heappop(heap)
                if cold.get(bid) == stamp:
                    del cold[bid]  # on_evicted will find it gone
                    victims.append(bid)
                    self.n_cold += 1
        else:
            for bid in self.cold:
                victims.append(bid)
                self.n_cold += 1
                if len(victims) >= n:
                    return victims
        for bid in self.idle:
            if len(victims) >= n:
                break
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        aged, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if age >= self.AGE_MS:
                aged.append((w.first_seen, i))
            else:
                cached = sb.get(w.session, 0) * bs if w.session is not None else 0
                cost = max(w.prompt_tokens - w.computed_tokens - cached, 0)
                rest.append((cost - self.AGE_W * age, i))
        if aged:
            self.n_aged += 1
            aged.sort()
        rest.sort()
        return [i for _, i in aged] + [i for _, i in rest]

    def stats(self):
        return {"cold_evictions": self.n_cold, "aged_order_calls": self.n_aged,
                "sessions": len(self.sess_reqs),
                "multi_request_sessions": sum(1 for c in self.sess_reqs.values() if c >= 2)}
