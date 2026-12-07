"""Shortest estimated uncached work first, with aging.

The policy cannot see the cache, so it estimates it from sessions: a session's
later prompt extends its earlier one, so if the session's last prompt was
admitted recently, only the new suffix is likely to need computing. A request's
key is its estimated uncached tokens minus AGE tokens per ms waited; smallest
key first. Aging bounds how long a long prompt can be passed over.
"""
from kvpolicy.sched_api import SchedPolicy as Base

AGE = 0.3          # tokens of priority gained per ms waited
FRESH_MS = 15000.0   # a session prefix younger than this is assumed cached
STALE_MS = 50000.0   # and one older than this assumed evicted
RISK = 0.1           # priority per estimated cached prefix token


class SchedPolicy(Base):
    def __init__(self, age=AGE, fresh_ms=FRESH_MS, stale_ms=STALE_MS, risk=RISK, **params):
        self.age = float(age)
        self.fresh = float(fresh_ms)
        self.span = max(1.0, float(stale_ms) - self.fresh)
        self.risk = float(risk)
        self.last = {}     # session -> (prompt tokens, time admitted)
        self.pending = {}  # request -> (session, prompt tokens) shown last pass
        self.calls = 0
        self.gaps = [0] * 8  # session re-arrival gaps, by power-of-two seconds

    def order(self, waiting, running, now):
        self.calls += 1
        # Requests shown last pass and gone now were admitted.
        if self.pending:
            present = {w.request for w in waiting}
            for r, (s, p) in self.pending.items():
                if r not in present and s is not None:
                    self.last[s] = (p, now)
        pending = {}
        age, fresh, span, last = self.age, self.fresh, self.span, self.last
        keys = []
        for i, w in enumerate(waiting):
            work = w.prompt_tokens - w.computed_tokens
            prev = last.get(w.session)
            if w.request not in self.pending and prev is not None:
                g = int(max(0.0, now - prev[1]) / 8000.0)
                self.gaps[min(7, g.bit_length())] += 1
            if not w.preempted and prev is not None and prev[0] < w.prompt_tokens:
                # Prefix counted as cached with probability falling linearly
                # from 1 at FRESH_MS to 0 at STALE_MS since it was admitted.
                cold = min(1.0, max(0.0, (now - prev[1] - fresh) / span))
                cached = prev[0] * (1.0 - cold)
                # A cached prefix may be evicted while it waits: favour big ones.
                work = w.prompt_tokens - cached - self.risk * cached
            pending[w.request] = (w.session, w.prompt_tokens)
            keys.append((work - age * (now - w.first_seen), i))
        self.pending = pending
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.last), "gaps_8s_log2": self.gaps}
