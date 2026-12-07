"""Shortest predicted job first, with a wait guard for the tail.

Queues only form when all 32 running slots are taken (the head of the queue is
never blocked otherwise), so the order decides who gets the next free slot. A
request holds its slot while it decodes, so job size is mostly output length.
A session's next prompt extends the previous one by that request's output plus
the new user message, so prompt growth between turns predicts output length.

Order: requests that have waited more than GUARD_MS go first in arrival order;
the rest by predicted output tokens plus estimated prefill / PREFILL_DIV,
minus AGE per ms waited.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, guard_ms=3000.0, age_per_ms=0.0, prefill_div=1e9, alpha=1.0,
                 cache_tokens=180000, sign=-1.0, **params):
        self.sign = float(sign)
        self.guard = float(guard_ms)
        self.age = float(age_per_ms)
        self.div = float(prefill_div)
        self.alpha = float(alpha)
        self.cache_tokens = float(cache_tokens)
        self.prev = {}        # request id -> (session, prompt_tokens)
        self.last = {}        # session -> (prompt_tokens, clock after its admission)
        self.grow = {}        # session -> EMA of prompt growth per turn
        self.seen = {}        # request id -> predicted output
        self.gsum = 0.0
        self.gn = 0
        self.clock = 0.0
        self.calls = 0

    def order(self, waiting, running, now):
        self.calls += 1
        present = set(w.request for w in waiting)
        for rid, (s, p) in self.prev.items():
            if rid not in present:
                self.clock += p
                self.last[s] = (p, self.clock)
                self.seen.pop(rid, None)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}
        n = len(waiting)
        if n < 2:
            for w in waiting:
                self.learn(w)
            return list(range(n))
        guard, div, age = self.guard, self.div, self.age
        keys = []
        for i, w in enumerate(waiting):
            pred, cost = self.learn(w)
            wait = now - w.first_seen
            if wait > guard:
                keys.append((0, 0.0, i))
            else:
                keys.append((1, self.sign * pred + cost / div - age * wait, i))
        keys.sort()
        return [k[2] for k in keys]

    def learn(self, w):
        """Return (predicted output tokens, estimated prefill tokens) for w."""
        s, p = w.session, w.prompt_tokens
        h = self.last.get(s)
        cost = p
        if h is not None and h[0] <= p and self.clock - h[1] + h[0] < self.cache_tokens:
            cost = p - h[0]
        r = self.seen.get(w.request)
        if r is None:
            if h is not None and h[0] <= p:
                g = p - h[0]
                self.gsum += g
                self.gn += 1
                e = self.grow.get(s)
                self.grow[s] = g if e is None else e + self.alpha * (g - e)
            r = self.grow.get(s)
            if r is None:
                r = self.gsum / self.gn if self.gn else 100.0
            self.seen[w.request] = r
        return r, cost

    def stats(self):
        return {"calls": self.calls, "mean_growth": self.gsum / self.gn if self.gn else 0}
