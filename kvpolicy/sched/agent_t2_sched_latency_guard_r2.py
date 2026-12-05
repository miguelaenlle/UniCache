"""Shortest modelled uncached work first, with an adaptive waiting-time deadline.

The policy is not told what is cached, so it keeps its own model of the
server's LRU prefix cache: each session's latest admitted prompt (plus a
guess at its answer) occupies blocks, sessions are ordered by last admission,
and the oldest fall out once the total passes the cache size. A waiting
request whose session is still in the model is assumed to reuse that prompt.

Order: overdue requests (and preempted ones) first, oldest first; then the
rest by modelled uncached tokens, fewest first. Cheap requests are mostly cache
hits, and serving them before their prefix is evicted keeps them cheap; a
request with nothing cached costs the same later.

The deadline guards the tail. It tracks what first come, first served would
have given: a request's FCFS wait is about the time until as many requests
have been admitted as were queued ahead of it on arrival, which does not
depend on the order chosen. The deadline is the largest such wait seen so
far, clamped to [min_deadline_ms, max_deadline_ms].
"""
import heapq
import math
from collections import OrderedDict

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, min_deadline_ms=4000.0, max_deadline_ms=14000.0, deadline_scale=1.0,
                 drain_scale=2.0, rate_window_ms=10000.0,
                 cache_blocks=7999, block=16, answer_tokens=150,
                 cached_bonus=0.1, **params):
        self.dmin = float(min_deadline_ms)
        self.dmax = float(max_deadline_ms)
        self.dscale = float(deadline_scale)
        self.cap = int(cache_blocks)
        self.block = int(block)
        self.ans = int(answer_tokens)
        self.beta = float(cached_bonus)
        self.lru = OrderedDict()   # session -> (prompt_tokens, blocks), oldest first
        self.used = 0
        self.prev = {}             # request -> (session, prompt_tokens) shown last pass
        self.admitted = 0
        self.virt = []             # heap of (admissions needed, first_seen)
        self.max_v = 0.0
        self.last_now = 0.0        # previous pass: when the requests gone now were admitted
        self.tau = float(rate_window_ms)
        self.kdrain = float(drain_scale)
        self.rate = 0.0            # admissions per ms, exponentially averaged
        self.max_drain = 0.0

    def _touch(self, s, p):
        lru = self.lru
        old = lru.pop(s, None)
        if old is not None:
            self.used -= old[1]
        b = (p + self.ans + self.block - 1) // self.block
        lru[s] = (p, b)
        self.used += b
        while self.used > self.cap and lru:
            _, (_, ob) = lru.popitem(last=False)
            self.used -= ob

    def order(self, waiting, running, now):
        prev = self.prev
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
        before = self.admitted
        for r, (s, p) in prev.items():
            if r not in cur:
                self.admitted += 1
                if s is not None:
                    self._touch(s, p)
        dt = now - self.last_now
        if dt > 0:
            decay = math.exp(-dt / self.tau)
            self.rate = self.rate * decay + (self.admitted - before) / self.tau
        ahead = 0
        for w in waiting:
            if w.request not in prev:
                heapq.heappush(self.virt, (self.admitted + ahead + 1, w.first_seen))
            ahead += 1
        self.prev = cur
        virt = self.virt
        while virt and virt[0][0] <= self.admitted:
            v = self.last_now - heapq.heappop(virt)[1]
            if v > self.max_v:
                self.max_v = v
        self.last_now = now
        n = len(waiting)
        if n < 2:
            return list(range(n))

        drain = n / self.rate if self.rate > 0 else 0.0
        self.max_drain = max(self.max_drain, drain)
        dl = min(self.dmax, max(self.dmin, self.dscale * self.max_v, self.kdrain * drain))
        lru = self.lru
        beta = self.beta

        def key(i):
            w = waiting[i]
            waited = now - w.first_seen
            if w.preempted or waited > dl:
                return (0, -waited, i)
            new = w.prompt_tokens - w.computed_tokens
            e = lru.get(w.session)
            if e is not None and e[0] <= w.prompt_tokens:
                new = w.prompt_tokens - e[0] - beta * e[0]
            return (1, new, i)

        return sorted(range(n), key=key)

    def stats(self):
        return {"max_fcfs_wait_ms": self.max_v, "max_drain_ms": self.max_drain,
                "admitted": self.admitted}
