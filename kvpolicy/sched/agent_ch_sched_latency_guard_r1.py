"""Cheapest estimated prefill first, with aging so long prompts are not starved.

Long prompts in this traffic repeat with identical lengths (the same document sent
again), and a repeat finds the first copy's prefix in the cache. So a request whose
prompt length was admitted recently is costed at a fraction of its length. While a
long prompt's first copy is still waiting, its duplicates are held back so they do
not all compute the same prefix in one pass.
"""
from kvpolicy.sched_api import SchedPolicy as Base

AGE_TOKENS_PER_MS = 1.0
HRRN = True
HRRN_BASE_MS = 200.0   # wait credited to a fresh request
HRRN_FIXED = 100.0     # tokens-equivalent fixed cost per request
HIT_COST = 0.1         # fraction of a cached prompt that still costs
CACHE_MEMORY_MS = 60000  # how long an admitted prompt is assumed to stay cached
DUP_MIN_TOKENS = 2048    # only long prompts are tracked as likely shared


class SchedPolicy(Base):
    def __init__(self, **params):
        self.admitted = {}   # prompt length -> engine clock when last admitted
        self.prev = {}       # request id -> prompt length, waiting last pass
        self.calls = 0
        self.hits_guessed = 0
        self.held = 0
        self.qhist = [0] * 4
        self.rhist = [0] * 5
        self.preempted = 0

    def order(self, waiting, running, now):
        self.calls += 1
        q = len(waiting)
        self.qhist[0 if q <= 1 else 1 if q <= 4 else 2 if q <= 16 else 3] += 1
        self.preempted += sum(1 for w in waiting if w.preempted and w.first_seen == now)
        self.rhist[min(running, 32) // 8] += 1
        cur = {w.request: w.prompt_tokens for w in waiting}
        for r, n in self.prev.items():
            if r not in cur and n >= DUP_MIN_TOKENS:
                self.admitted[n] = now
        self.prev = cur

        keys = []
        firsts = set()
        held = []
        for i, w in enumerate(waiting):
            n = w.prompt_tokens - w.computed_tokens
            if w.prompt_tokens >= DUP_MIN_TOKENS:
                t = self.admitted.get(w.prompt_tokens)
                if t is not None and now - t < CACHE_MEMORY_MS:
                    n *= HIT_COST
                    if w.first_seen == now:
                        self.hits_guessed += 1
                elif w.prompt_tokens in firsts:
                    held.append(i)
                    continue
                else:
                    firsts.add(w.prompt_tokens)
            if HRRN:
                keys.append((-(now - w.first_seen + HRRN_BASE_MS) / (n + HRRN_FIXED), i))
            else:
                keys.append((n - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        keys.sort()
        self.held += len(held)
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "hits_guessed": self.hits_guessed,
                "held": self.held, "lengths_tracked": len(self.admitted),
                "queue_le1_le4_le16_more": self.qhist, "running_by8": self.rhist,
                "preempted": self.preempted}
