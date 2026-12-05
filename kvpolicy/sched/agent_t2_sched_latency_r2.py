"""Shortest estimated uncached prefill first, with aging.

A session's later prompts extend its earlier ones, so a request's cached prefix is
estimated as the longest earlier prompt seen in the same session, unless more
tokens than the cache holds have been admitted since (then assume it was evicted).
Key = estimated uncached tokens - AGE * ms waited; smallest first.
"""
from kvpolicy.sched_api import SchedPolicy as Base

CACHE_TOKENS = 7999 * 16


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=0.0, evict_frac=0.5, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.horizon = CACHE_TOKENS * float(evict_frac)
        self.sess_len = {}      # session -> longest prompt admitted (approx)
        self.sess_mark = {}     # session -> traffic counter at last touch
        self.traffic = 0        # cumulative new tokens seen at admission
        self.seen = set()       # requests already shown
        self.calls = 0
        self.est_hits = 0
        self.est_total = 0

    def _cached(self, w):
        if w.preempted or w.session is None:
            return 0
        prev = self.sess_len.get(w.session)
        if prev is None or prev > w.prompt_tokens:
            return 0
        if self.traffic - self.sess_mark[w.session] > self.horizon:
            return 0
        return prev

    def order(self, waiting, running, now):
        self.calls += 1
        age = self.age
        keys = []
        for i, w in enumerate(waiting):
            new = w.prompt_tokens - max(self._cached(w), w.computed_tokens)
            keys.append((new - age * (now - w.first_seen), i, new))
        keys.sort()
        # Account for requests we expect to be admitted this pass (first fits under budget).
        budget = 8192
        slots = 32 - running
        for _, i, new in keys:
            if slots <= 0 or new > budget:
                break
            w = waiting[i]
            if w.request not in self.seen:
                self.seen.add(w.request)
                self.est_total += w.prompt_tokens
                self.est_hits += w.prompt_tokens - new
                self.traffic += new
                if w.session is not None:
                    if w.prompt_tokens >= self.sess_len.get(w.session, 0):
                        self.sess_len[w.session] = w.prompt_tokens
                    self.sess_mark[w.session] = self.traffic
            budget -= new
            slots -= 1
        return [i for _, i, _ in keys]

    def stats(self):
        return {"calls": self.calls,
                "est_hit_pct": round(100.0 * self.est_hits / max(1, self.est_total), 2),
                "sessions": len(self.sess_len)}
