"""Deadline-aware, cache-aware ordering for goodput.

Each waiting request gets an estimated cost: the prompt tokens it probably has
to compute. A session's later prompts extend its earlier ones, so if the
session's previous prompt was seen recently its length is assumed cached.
Requests that have already waited past the TTFT target cannot count towards
goodput any more, so they go after the ones that still can. Within each group,
cheapest first.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, deadline_ms=1800.0, cache_ttl_ms=300000.0, **params):
        self.deadline = float(deadline_ms)
        self.ttl = float(cache_ttl_ms)
        self.last = {}      # session -> (prompt_tokens, time seen)
        self.hit_cost = 0.0 # a cached token costs about a tenth of a computed one
        self.hold_late = True
        self.spare = 8    # below this many running, late requests may run too
        self.calls = 0

    def order(self, waiting, running, now):
        self.calls += 1
        last = self.last
        keys = []
        for i, w in enumerate(waiting):
            cost = w.prompt_tokens - w.computed_tokens
            if not w.preempted and w.session is not None:
                prev = last.get(w.session)
                if prev is not None and prev[0] < w.prompt_tokens and now - prev[1] < self.ttl:
                    cost -= (1.0 - self.hit_cost) * prev[0]
            late = now - w.first_seen > self.deadline
            keys.append((late, cost, i))
        keys.sort()
        for w in waiting:
            if w.session is not None:
                prev = last.get(w.session)
                if prev is None or prev[0] < w.prompt_tokens:
                    last[w.session] = (w.prompt_tokens, now)
        if self.hold_late and running >= self.spare:
            return [k[2] for k in keys if not k[0]]
        return [k[2] for k in keys]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.last)}
