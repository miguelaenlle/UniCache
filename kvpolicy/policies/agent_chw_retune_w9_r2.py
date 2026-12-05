"""Joint policy: prefix-aware eviction plus shortest-uncached-work-first admission
with aging (to keep the TTFT tail bounded)."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 60000.0  # idle-time credit for a block that has been reused
AGE_MS = 2000.0         # waiting this long cancels this many tokens of size penalty
TOK_PER_MS = 4.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_blocks = {}  # session -> deepest cached prompt depth
        self.n_hit_blocks = 0
        self.n_idle = 0
        self.plens = []

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        return now + (HIT_BONUS_MS if block.hits else 0.0) - block.depth * 0.001

    def on_cached(self, block, now):
        pass

    def on_idle(self, block, now):
        self.seq += 1
        self.n_idle += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hit_blocks += 1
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
        if len(self.plens) < 5000:
            for w in waiting:
                self.plens.append(w.prompt_tokens)

        def score(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            rem = w.prompt_tokens - w.computed_tokens
            return rem / TOK_PER_MS - (now - w.first_seen) * (AGE_MS / 1000.0)

        return sorted(range(len(waiting)), key=score)

    def stats(self):
        p = sorted(self.plens)
        q = {}
        if p:
            for f in (0.1, 0.5, 0.9, 0.99):
                q["plen_p%d" % int(f * 100)] = p[int(f * (len(p) - 1))]
        q["hit_blocks"] = self.n_hit_blocks
        q["idle_events"] = self.n_idle
        return q
