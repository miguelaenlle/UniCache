"""First come, first served, holding admissions while many requests run.

Every running request makes each decode step slower and pins its KV blocks,
which pushes idle prefixes of other sessions out of the cache. While RUN_CAP
or more requests are running, the whole queue is held back. Once running drops
below RUN_CAP the whole queue is offered in arrival order, so the cap is leaky:
a burst can take the batch above it, and the queue cannot build up behind it.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, run_cap=19, sjf=True, hit_cost=0.1, age_tokens_per_ms=1.0, **params):
        self.run_cap = int(run_cap)
        self.sjf = sjf
        self.hit_cost = float(hit_cost)
        self.age = float(age_tokens_per_ms)
        self.last = {}   # session -> longest prompt seen
        self.prev = {}   # request -> its session's longest prompt before it
        self.calls = 0
        self.held = 0

    def order(self, waiting, running, now):
        self.calls += 1
        if self.sjf:
            for w in waiting:
                if w.request not in self.prev and w.session is not None:
                    p = self.last.get(w.session, 0)
                    self.prev[w.request] = p
                    self.last[w.session] = max(p, w.prompt_tokens)
        if running >= self.run_cap:
            self.held += 1
            return []
        if not self.sjf:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            todo = w.prompt_tokens - w.computed_tokens
            hit = 0 if w.preempted else min(self.prev.get(w.request, 0), todo)
            cost = todo - hit + self.hit_cost * hit
            keys.append((cost - self.age * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "held_passes": self.held}
