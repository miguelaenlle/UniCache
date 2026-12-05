"""Returning sessions first, in the order their sessions started; new sessions after, in arrival order.

A request from a session the policy has seen before most likely extends a prompt
whose KV is still cached, so it is cheap to admit, and finishing a session that
has started frees its cache sooner (the queue order of Continuum, without its
retention rule). Preempted requests stay in front.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, **params):
        self.started = {}   # session -> order in which it was first seen
        self.requests = {}  # session -> first request seen

    def order(self, waiting, running, now):
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            if s is None:
                keys.append((1, 0, i))
                continue
            if s not in self.started:
                self.started[s] = len(self.started)
                self.requests[s] = w.request
            returning = self.requests[s] != w.request
            keys.append((0 if w.preempted else 1 if returning else 2, self.started[s] if returning else 0, i))
        return sorted(range(len(waiting)), key=lambda i: keys[i])

    def stats(self):
        return {"sessions": len(self.started)}
