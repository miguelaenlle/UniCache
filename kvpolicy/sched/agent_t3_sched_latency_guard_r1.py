"""Batched admission, roughly first come, first served.

A pass that computes any prompt costs ~35 ms more than a decode-only pass, whatever
the number of prompts in it, and every running request waits for it. So when only a
few slots are free, hold the queue until MIN_FREE slots are free, unless the oldest
waiting request has been held for MAX_HOLD_MS.

Order is by arrival time plus MS_PER_TOKEN for each prompt token the request probably
has to compute (its prompt minus what its session's last admitted request likely left
in the cache), so cheap prompts may overtake by a bounded amount.
"""
from kvpolicy.sched_api import SchedPolicy as Base

MAX_RUNNING = 32
MIN_FREE = 3
MAX_HOLD_MS = 1000.0
MS_PER_TOKEN = 1.0
WARM_MS = 20000.0


class SchedPolicy(Base):
    def __init__(self, min_free=MIN_FREE, max_hold_ms=MAX_HOLD_MS,
                 ms_per_token=MS_PER_TOKEN, warm_ms=WARM_MS, **params):
        self.min_free = int(min_free)
        self.max_hold = float(max_hold_ms)
        self.per_tok = float(ms_per_token)
        self.warm = float(warm_ms)
        self.hold_since = None
        self.held = 0
        self.last = {}      # session -> (prompt tokens, clock) of its last admitted request
        self.prev = {}      # request -> (session, prompt tokens), waiting at the last pass

    def order(self, waiting, running, now):
        if self.prev:
            cur = set(w.request for w in waiting)
            for req, (sess, pt) in self.prev.items():
                if req not in cur and sess is not None:
                    self.last[sess] = (pt, now)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}

        free = MAX_RUNNING - running
        if 0 < free < self.min_free and free < len(waiting):
            if self.hold_since is None:
                self.hold_since = now
            if now - self.hold_since < self.max_hold:
                self.held += 1
                return []
        self.hold_since = None

        keys = []
        for i, w in enumerate(waiting):
            cost = w.prompt_tokens - w.computed_tokens
            prev = self.last.get(w.session)
            if prev is not None and not w.preempted and now - prev[1] < self.warm \
                    and prev[0] <= w.prompt_tokens:
                cost -= prev[0]
            keys.append((w.first_seen + self.per_tok * cost, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"held_passes": self.held}
