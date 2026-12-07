"""Shortest estimated uncached work first, with aging and a hard wait cap.

A session's later prompts extend its earlier ones. The policy keeps a shadow LRU
of admitted sessions' prompts (in 16-token blocks, capped at the cache size) to
guess which sessions still have their prefix cached. Estimated work is the prompt
minus that cached prefix. Requests waiting longer than CAP_MS jump ahead in
arrival order, to protect the TTFT tail.
"""
from collections import OrderedDict

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=500.0, cap_ms=6000.0, cache_blocks=12999,
                 miss_weight=1.0, risk_blocks=4000.0, risk_weight=4.0, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.cap = float(cap_ms)
        self.capacity = int(cache_blocks)
        self.miss_weight = float(miss_weight)
        self.risk_blocks = float(risk_blocks)
        self.risk_weight = float(risk_weight)
        self.lru = OrderedDict()   # session -> cached blocks, oldest first
        self.total = 0
        self.prev = {}             # request -> (session, prompt_tokens) shown last pass
        self.calls = 0
        self.capped = 0
        self.est_hits = 0
        self.admitted = 0

    def _admit(self, s, p):
        lru = self.lru
        old = lru.pop(s, 0)
        self.total -= old
        if old:
            self.est_hits += 1
        self.admitted += 1
        b = p // 16
        lru[s] = b
        self.total += b
        while self.total > self.capacity and lru:
            _, ob = lru.popitem(last=False)
            self.total -= ob

    def order(self, waiting, running, now):
        self.calls += 1
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
        # requests that left the queue since last pass were admitted
        for r, (s, p) in self.prev.items():
            if r not in cur and s is not None:
                self._admit(s, p)
        self.prev = cur

        lru = self.lru
        age = self.age
        cap = self.cap
        mw = self.miss_weight
        # blocks ahead of each waiting session in the shadow LRU (near 0: about to be evicted)
        depth = {}
        rb = self.risk_blocks
        if rb > 0:
            want = set(w.session for w in waiting)
            acc = 0
            for s, b in lru.items():
                if acc >= rb:
                    break
                if s in want:
                    depth[s] = acc
                acc += b
        rw = self.risk_weight
        urgent = []
        keys = []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited >= cap:
                urgent.append((w.first_seen, i))
                continue
            work = w.prompt_tokens - w.computed_tokens
            if not w.preempted and w.session is not None:
                cached = lru.get(w.session, 0) * 16
                if cached > work:
                    cached = work
                work = mw * (work - cached) + cached * 0.1
                d = depth.get(w.session)
                if d is not None:
                    work -= rw * mw * cached * (1.0 - d / rb)
            keys.append((work - age * waited, i))
        urgent.sort()
        keys.sort()
        if urgent:
            self.capped += 1
        return [i for _, i in urgent] + [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "capped_calls": self.capped,
                "admitted": self.admitted, "est_hits": self.est_hits}
