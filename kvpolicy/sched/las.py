"""Least attained service per session first (the idea behind Autellix's program-level
scheduling, without preemption and without its priority levels).

A session's attained service is the prompt tokens of its requests that have already been
admitted; output tokens are not visible to a scheduling policy here. Requests of the
session that has received the least go first; ties by arrival.
"""
from collections import defaultdict

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, **params):
        self.attained = defaultdict(int)  # session -> prompt tokens admitted so far
        self.pending = {}                 # request -> (session, prompt tokens) while it waits

    def order(self, waiting, running, now):
        here = {w.request for w in waiting}
        for request in [r for r in self.pending if r not in here]:  # admitted since the last call
            session, tokens = self.pending.pop(request)
            self.attained[session] += tokens
        for w in waiting:
            self.pending.setdefault(w.request, (w.session, w.prompt_tokens))
        return sorted(range(len(waiting)), key=lambda i: (self.attained[waiting[i].session], waiting[i].first_seen, i))

    def stats(self):
        return {"sessions": len(self.attained)}
