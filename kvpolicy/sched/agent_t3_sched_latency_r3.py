"""Longest prompt first, newest first among equals.

Requests that can still meet the 2 s time-to-first-token target (waited less
than FRESH_MS) go before those that already missed it; within each group the
key is the prompt length, optionally minus the part the session's previous
prompt probably left in the cache.
"""
from kvpolicy.sched_api import SchedPolicy as Base

FRESH_MS = 1e12
USE_UNCACHED = -1.0    # weight on the cached-prefix discount
BLOCK = 16


class SchedPolicy(Base):
    def __init__(self, **params):
        self.seen = {}     # session -> [last request, its prompt, previous prompt]

    def order(self, waiting, running, now):
        seen = self.seen
        fresh = []
        stale = []
        for i, w in enumerate(waiting):
            prev = 0
            sess = w.session
            if sess is not None:
                rec = seen.get(sess)
                if rec is None:
                    seen[sess] = [w.request, w.prompt_tokens, 0]
                elif rec[0] != w.request:
                    rec[2] = rec[1] if rec[1] <= w.prompt_tokens else 0
                    rec[0] = w.request
                    rec[1] = w.prompt_tokens
                    prev = rec[2]
                else:
                    prev = rec[2]
            if w.preempted:
                stale.append((-1e18, 0.0, i))
                continue
            size = w.prompt_tokens - USE_UNCACHED * (prev // BLOCK) * BLOCK
            if now - w.first_seen < FRESH_MS:
                fresh.append((-size, -w.first_seen, i))
            else:
                stale.append((-size, -w.first_seen, i))
        fresh.sort()
        stale.sort()
        return [k[2] for k in fresh] + [k[2] for k in stale]
