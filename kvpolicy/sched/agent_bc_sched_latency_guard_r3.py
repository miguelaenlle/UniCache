"""Cheapest-uncached-prefill first, with aging; preempted requests first.

A request's cost is its prompt minus the prefix its session probably has
cached (the longest prompt seen for that session, while it was recent).
Key = cost - AGE tokens per second waited (much faster past LATE_MS);
smallest key goes first. While preempted requests wait (the cache is
full), only they are offered, so new requests do not push out more
running ones.
"""
from kvpolicy.sched_api import SchedPolicy as Base

AGE_TOKENS_PER_S = 300.0
LATE_MS = 45000.0
LATE_AGE = 0.0          # extra tokens per ms waited beyond LATE_MS
CACHE_TTL_MS = 120000.0
HIT_BONUS = 4000.0       # extra tokens credited to a likely cache hit
SMALL_TOKENS = 2048     # still offered while preempted requests wait


class SchedPolicy(Base):
    def __init__(self, **params):
        self.age = AGE_TOKENS_PER_S / 1000.0
        self.seen = {}      # session -> (prompt tokens, last time seen)
        self.calls = 0
        self.preempted = 0
        self.hinted = 0

    def order(self, waiting, running, now):
        self.calls += 1
        seen = self.seen
        age = self.age
        keys = []
        for i, w in enumerate(waiting):
            cost = w.prompt_tokens - w.computed_tokens
            s = w.session
            if w.preempted:
                self.preempted += 1
            elif s is not None:
                prev = seen.get(s)
                if prev is not None and prev[0] < w.prompt_tokens and now - prev[1] < CACHE_TTL_MS:
                    cost -= prev[0] + HIT_BONUS
                    self.hinted += 1
            waited = now - w.first_seen
            if waited > LATE_MS:
                cost -= LATE_AGE * (waited - LATE_MS)
            keys.append((0 if w.preempted else 1, cost - age * waited, i, cost))
        keys.sort()
        for w in waiting:
            if w.session is not None:
                prev = seen.get(w.session)
                if prev is None or prev[0] < w.prompt_tokens:
                    seen[w.session] = (w.prompt_tokens, now)
        if keys and keys[0][0] == 0:
            return [k[2] for k in keys if k[0] == 0 or k[3] < SMALL_TOKENS]
        return [k[2] for k in keys]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.seen),
                "preempted_seen": self.preempted, "hinted": self.hinted}
