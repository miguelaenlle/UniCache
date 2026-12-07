"""Shortest estimated uncached work first, with aging.

A request's work is its prompt minus what is probably cached: for a session
seen before, the previous prompt of that session (if it ran recently enough
to still be cached). Key = work - AGE * waited_ms; smallest first.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=100.0, warm_ms=60000.0, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.warm_ms = float(warm_ms)
        self.sess = {}      # session -> (prompt_tokens, last time seen admitted/waiting)
        self.calls = 0
        self.seen = set()
        self.repeat = 0
        self.plens = []

    def order(self, waiting, running, now):
        self.calls += 1
        sess = self.sess
        keys = []
        for i, w in enumerate(waiting):
            work = w.prompt_tokens - w.computed_tokens
            s = w.session
            if s is not None and not w.preempted:
                prev = sess.get(s)
                if prev is not None and prev[0] < w.prompt_tokens and now - prev[1] < self.warm_ms:
                    work -= prev[0]
            keys.append((work - self.age * (now - w.first_seen), i))
            if w.request not in self.seen:
                self.seen.add(w.request)
                if s in sess:
                    self.repeat += 1
                if len(self.plens) < 20000:
                    self.plens.append(w.prompt_tokens)
        keys.sort()
        out = [i for _, i in keys]
        # remember sessions; the head of the order is likely admitted now
        for i, w in enumerate(waiting):
            if w.session is not None:
                prev = sess.get(w.session)
                if prev is None or prev[0] <= w.prompt_tokens:
                    sess[w.session] = (w.prompt_tokens, now)
        return out

    def stats(self):
        p = sorted(self.plens)
        q = lambda f: p[int(f * (len(p) - 1))] if p else 0
        return {"requests": len(self.seen), "repeat_session": self.repeat,
                "plen_p10": q(.1), "plen_p50": q(.5), "plen_p90": q(.9), "plen_max": q(1.0)}
