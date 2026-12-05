"""Shortest predicted output first.

The server is bound by its 32 running slots, so mean latency falls when the
requests that will hold a slot for the least time go first. Output length is
not known, but a session's next prompt extends the previous one by roughly the
previous answer plus the new user message, so the growth `delta` between turns
is a proxy for output length:

- a follow-up turn is predicted to produce about what its session's last turn
  did (its own delta), plus OFF;
- a first turn is predicted from its prompt length: the mean delta seen after
  prompts of that size so far (learned online, shrunk toward a prior in which
  longer prompts get shorter answers).

Each request's key is fixed when it is first seen. Preempted requests go first.
"""
from kvpolicy.sched_api import SchedPolicy as Base

BUCKET = 256
NBUCKETS = 16


class SchedPolicy(Base):
    def __init__(self, slope=0.12, off=200.0, prior_n=20.0, learn=False, **params):
        self.slope = float(slope)
        self.off = float(off)
        self.prior_n = float(prior_n)
        self.learn = bool(learn)
        self.guard = float(params.get("guard_ms", 60000.0))
        self.ema = float(params.get("ema", 0.5))
        self.last_prompt = {}   # session -> prompt length of its latest request
        self.delta = {}         # session -> growth of its latest request over the one before
        self.key = {}           # request -> priority key (smaller first)
        self.bsum = [0.0] * NBUCKETS
        self.bcnt = [0] * NBUCKETS
        self.calls = 0

    def _first_turn(self, prompt):
        prior = 340.0 - self.slope * prompt
        if not self.learn:
            return prior
        b = min(NBUCKETS - 1, prompt // BUCKET)
        return (self.bsum[b] + self.prior_n * prior) / (self.bcnt[b] + self.prior_n)

    def _new(self, w):
        s, p = w.session, w.prompt_tokens
        prev = self.last_prompt.get(s) if s is not None else None
        if prev is not None and p > prev:
            d = p - prev
            b = min(NBUCKETS - 1, prev // BUCKET)
            self.bsum[b] += d
            self.bcnt[b] += 1
            old = self.delta.get(s)
            self.delta[s] = d if old is None else self.ema * d + (1.0 - self.ema) * old
        if s is not None and (prev is None or p > prev):
            self.last_prompt[s] = p
        d = self.delta.get(s) if s is not None else None
        return self._first_turn(p) if d is None else d + self.off

    def order(self, waiting, running, now):
        self.calls += 1
        key = self.key
        keys = []
        for i, w in enumerate(waiting):
            k = key.get(w.request)
            if k is None:
                k = key[w.request] = self._new(w)
            if w.preempted:
                k = -1e18
            elif now - w.first_seen > self.guard:
                k = -1e9 - (now - w.first_seen)
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.last_prompt),
                "bucket_mean_delta": [round(self.bsum[b] / self.bcnt[b]) if self.bcnt[b] else None
                                      for b in range(NBUCKETS)],
                "bucket_count": self.bcnt}
