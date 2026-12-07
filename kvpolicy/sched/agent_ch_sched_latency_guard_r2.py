"""Cache-aware shortest-job-first, with aging.

Long prompts in this traffic repeat across sessions with the same (or nearly the
same) length: the same document with a different question. A long prompt whose
length was admitted recently is likely to find its prefix in the cache and
costs about a tenth of its length; an unseen one costs its full length. The key
is that estimated cost minus AGE tokens for every second waited.
"""
import bisect

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=500.0, hit_factor=0.1, min_long=1024,
                 tol=0.01, ttl_ms=60000.0, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.hit = float(hit_factor)
        self.min_long = int(min_long)
        self.tol = float(tol)
        self.ttl = float(ttl_ms)
        self.lens = []        # sorted long prompt lengths admitted so far
        self.last = {}        # length -> engine clock when last admitted
        self.prev = {}        # request -> prompt length, waiting at the last call
        self.hits = 0
        self.longs = 0

    def _cached(self, p, now):
        lens = self.lens
        d = max(16, int(p * self.tol))
        j = bisect.bisect_left(lens, p - d)
        while j < len(lens) and lens[j] <= p + d:
            if now - self.last[lens[j]] < self.ttl:
                return True
            j += 1
        return False

    def order(self, waiting, running, now):
        cur = {w.request: w.prompt_tokens for w in waiting}
        for r, p in self.prev.items():
            if r not in cur and p >= self.min_long:
                if p not in self.last:
                    bisect.insort(self.lens, p)
                self.last[p] = now
        self.prev = cur

        age, hit, min_long = self.age, self.hit, self.min_long
        keys = []
        for i, w in enumerate(waiting):
            cost = w.prompt_tokens - w.computed_tokens
            if w.prompt_tokens >= min_long and self._cached(w.prompt_tokens, now):
                cost *= hit
            keys.append((cost - age * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"long_lengths": len(self.lens)}
