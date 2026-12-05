"""Likely cache hits first, then first come, first served, with aging.

The policy cannot see the cache, so it models it: when a session's request is
admitted we remember its prompt length and a global counter of prompt tokens
admitted since. A later request of that session is assumed to find that prefix
cached if fewer than HORIZON prompt tokens have been admitted in between (the
cache is LRU). Order: misses that have waited over MAX_WAIT_MS, then likely
hits, then the other misses; each group in arrival order.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, horizon_tokens=600000, max_wait_ms=1e12, age_tokens_per_s=100.0, **params):
        self.horizon = float(horizon_tokens)
        self.max_wait = float(max_wait_ms)
        self.age = float(age_tokens_per_s) / 1000.0
        self.admitted = 0.0       # prompt tokens admitted so far
        self.sess = {}            # session -> (prompt_tokens, admitted at its admission)
        self.prev = {}            # request -> (session, prompt) of last pass
        self.admits = 0
        self.est_hits = 0

    def order(self, waiting, running, now):
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
        # requests that left the queue were admitted
        for r, (sess, plen) in self.prev.items():
            if r not in cur:
                self.admits += 1
                self.admitted += plen
                if sess is not None:
                    self.sess[sess] = (plen, self.admitted)
        self.prev = cur
        limit = self.admitted - self.horizon
        late = now - self.max_wait
        cls = []
        for w in waiting:
            s = self.sess.get(w.session)
            if s is not None and s[1] > limit and s[0] <= w.prompt_tokens:
                cls.append(1)
            elif w.first_seen < late:
                cls.append(0)
            else:
                cls.append(2)
        age = self.age
        return sorted(range(len(waiting)),
                      key=lambda i: (cls[i], waiting[i].prompt_tokens
                                     - age * (now - waiting[i].first_seen) if cls[i] == 2 else 0, i))

    def stats(self):
        return {"admits": self.admits, "sessions": len(self.sess)}
