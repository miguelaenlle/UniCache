"""Shortest prompt first, with aging.

A request's key is the prompt tokens it still has to compute minus AGE_TOKENS_PER_S
for every second it has waited; smallest key goes first. With AGE_TOKENS_PER_S = 0
this is plain shortest-job-first, which can starve long prompts.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=0.0, **params):
        self.age = float(age_tokens_per_s) / 1000.0

    def order(self, waiting, running, now):
        key = lambda i: (waiting[i].prompt_tokens - waiting[i].computed_tokens
                         - self.age * (now - waiting[i].first_seen), i)
        return sorted(range(len(waiting)), key=key)
