"""Joint policy: hit-aware eviction plus cache-aware shortest-job-first admission
with aging (to protect tail time to first token)."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 60000.0   # an idle block that has been reused counts as this much more recent
AGE_LIMIT_MS = 30000.0   # waiting longer than this: strictly first come first served
TOKEN_MS = 1.0           # ms of waiting credited per uncached prompt token


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}      # id -> stamp of live heap entry
        self.seq = 0
        self.sess_last = {}  # session -> last time its blocks turned idle
        self.n_hit = 0
        self.n_hit_idle = 0
        self.n_out = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        if block.hits:
            k += HIT_BONUS_MS
        return k

    def on_cached(self, block, now):
        if block.is_output:
            self.n_out += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.session is not None:
            self.sess_last[block.session] = now
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hit += 1
        if was_idle:
            self.n_hit_idle += 1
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
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        old, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if w.preempted or age >= AGE_LIMIT_MS:
                old.append(i)
            else:
                cost = w.prompt_tokens - w.computed_tokens
                if w.session in self.sess_last:
                    cost *= 0.3
                rest.append((cost * TOKEN_MS - age, i))
        rest.sort()
        return old + [i for _, i in rest]

    def stats(self):
        return {"hits": self.n_hit, "hits_idle": self.n_hit_idle, "output_blocks": self.n_out,
                "sessions": len(self.sess_last)}
