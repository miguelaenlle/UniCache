"""Cheapest estimated work first, with waiting-time deadlines.

A request's cost is the prompt tokens it is expected to compute: its prompt
minus the prefix its session probably still has in cache (the prompt of that
session's last admitted request, if admitted within cache_ttl_ms). Order:
  1. requests waiting longer than late_ms, oldest first (bounds the worst case);
  2. requests waiting longer than deadline_ms, cheapest first;
  3. everything else, cheapest first.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, deadline_ms=33000.0, late_ms=40000.0,
                 cache_ttl_ms=300000.0, prefix_bonus=1.15, **params):
        self.bonus = float(prefix_bonus)
        self.deadline = float(deadline_ms)
        self.late = float(late_ms)
        self.ttl = float(cache_ttl_ms)
        self.sess = {}        # session -> (prompt tokens, time admitted)
        self.prev = {}        # request -> (session, prompt tokens) shown last pass
        self.calls = 0
        self.urgent = 0
        self.late_n = 0

    def order(self, waiting, running, now):
        self.calls += 1
        cur = set()
        for w in waiting:
            cur.add(w.request)
        # requests that left the queue since last pass were admitted
        sess = self.sess
        for r, (s, p) in self.prev.items():
            if r not in cur and s is not None:
                sess[s] = (p, now)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}

        ttl = self.ttl
        cutoff = now - self.deadline
        late_cut = now - self.late
        late = []
        urgent = []
        rest = []
        for i, w in enumerate(waiting):
            if w.first_seen < late_cut:
                late.append((w.first_seen, i))
                continue
            cost = w.prompt_tokens
            e = sess.get(w.session)
            if e is not None and now - e[1] < ttl and e[0] <= cost:
                cost -= e[0] * self.bonus
            if w.first_seen < cutoff:
                urgent.append((cost, i))
            else:
                rest.append((cost, i))
        late.sort()
        urgent.sort()
        rest.sort()
        self.urgent += len(urgent)
        self.late_n += len(late)
        return [i for _, i in late] + [i for _, i in urgent] + [i for _, i in rest]

    def stats(self):
        return {"calls": self.calls, "urgent": self.urgent, "late": self.late_n,
                "sessions": len(self.sess)}
