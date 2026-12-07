"""Shortest remaining prompt first, with aging.

A request's key is the prompt tokens it still has to compute minus AGE tokens
for every second it has waited; smallest key goes first. Measured with
stats(): a session's next turn arrives minutes after the previous one, by
which time its prefix has been evicted, so session history is not used.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=200.0, **params):
        self.age = float(age_tokens_per_s) / 1000.0

    def order(self, waiting, running, now):
        age = self.age
        key = lambda i: (waiting[i].prompt_tokens - waiting[i].computed_tokens
                         - age * (now - waiting[i].first_seen), i)
        out = sorted(range(len(waiting)), key=key)
        if running >= 16:
            out = [i for i in out if waiting[i].prompt_tokens < 6000
                   or now - waiting[i].first_seen > 3000.0]
        return out
