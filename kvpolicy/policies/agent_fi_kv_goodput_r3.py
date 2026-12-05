"""Chain-consistent LRU with per-session adjustments.

A finished request releases its blocks tail to head at one instant; we treat
such a run of on_idle calls as one release and rank it by the releasing
session (the owner of the tail block), not by whoever computed each block, so
a shared prefix is never ranked below the tail that depends on it. Keys are
forced non-decreasing toward the head for the same reason.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.seq = 0
        self.last_req = {}       # session -> last request id
        self.last_idle = {}      # session -> last release time
        self.gap = {}            # session -> last inter-request gap
        self.run_now = None
        self.run_depth = 0
        self.run_sess = None
        self.run_key = 0.0
        self.slow_pen = params.get("slow_pen", 1e7)
        self.c = params.get("c", 3.0)
        self.alpha = params.get("alpha", 0.002)
        self.horizon = 1e9       # EMA of idle age at eviction, ms
        self.n_demoted = 0
        self.n_runs = 0
        self.out_first = params.get("out_first", False)

    def on_cached(self, block, now):
        s = block.session
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            if s in self.last_idle:
                self.gap[s] = now - self.last_idle[s]

    def base_key(self, sess, now):
        k = now
        if self.gap.get(sess, 0) > self.c * self.horizon:
            k -= self.slow_pen
            self.n_demoted += 1
        return k

    def on_idle(self, block, now):
        if now == self.run_now and block.depth < self.run_depth:
            k = max(self.run_key, self.base_key(self.run_sess, now))
        else:
            self.run_sess = block.session
            self.n_runs += 1
            k = self.base_key(block.session, now)
        self.run_now, self.run_depth = now, block.depth
        self.last_idle[self.run_sess] = now
        if block.is_output and self.out_first:
            key = -1e18
        else:
            key = k
            self.run_key = k
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.idle_since is not None:
            a = now - block.idle_since
            if self.horizon > 1e8:
                self.horizon = a
            else:
                self.horizon += self.alpha * (a - self.horizon)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"runs": self.n_runs, "demoted_runs": self.n_demoted,
                "horizon_end_ms": round(self.horizon)}
