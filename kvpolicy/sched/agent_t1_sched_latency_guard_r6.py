"""Shortest estimated uncached work first, with aging.

For each session we remember the prompt length of its last admitted request
and a running counter of prompt tokens admitted by the server at that moment.
The cache holds about CACHE_TOKENS tokens and evicts LRU, so if fewer than
that many tokens have been admitted since, the session's prefix is probably
still cached and only the new suffix must be computed.

Key = estimated uncached tokens - AGE tokens per ms waited; smallest first.
Aging bounds the wait of long cold prompts (protects p99 TTFT).
"""
from kvpolicy.sched_api import SchedPolicy as Base

CACHE_TOKENS = 12999 * 16


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=2000.0, warm_frac=1.0, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.cold_wait = 6000.0
        self.warm = warm_frac * CACHE_TOKENS
        self.sess = {}        # session -> (prompt_tokens, admitted counter)
        self.admitted = 0     # cumulative prompt tokens admitted
        self.prev = {}        # request -> (session, prompt_tokens) waiting last pass
        self.calls = 0
        self.warm_hits = 0
        self.seen = 0

    def est(self, w):
        s = self.sess.get(w.session) if w.session is not None else None
        if s is not None and not w.preempted and self.admitted - s[1] < self.warm \
                and s[0] <= w.prompt_tokens:
            return w.prompt_tokens - s[0]
        return w.prompt_tokens

    def order(self, waiting, running, now):
        self.calls += 1
        cur = {w.request for w in waiting}
        for r, (sess, pt, new) in self.prev.items():
            if r not in cur:
                # only uncached tokens push other blocks toward eviction
                self.admitted += new
                if sess is not None:
                    self.sess[sess] = (pt, self.admitted)
        ests = [self.est(w) for w in waiting]
        self.prev = {w.request: (w.session, w.prompt_tokens, e) for w, e in zip(waiting, ests)}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        self.seen += len(waiting)
        self.warm_hits += sum(1 for w, e in zip(waiting, ests) if e < w.prompt_tokens)
        age = self.age
        keys = []
        for i, w in enumerate(waiting):
            if now - w.first_seen >= self.cold_wait:
                # waited too long: arrival order, ahead of everything
                keys.append((0, -1e18, i))
            elif ests[i] < w.prompt_tokens:
                # warm: the most recently touched session goes first
                keys.append((0, -self.sess[w.session][1], i))
            else:
                keys.append((1, 0, i))
        keys.sort()
        return [k[-1] for k in keys]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.sess),
                "warm_frac": self.warm_hits / max(1, self.seen), "admitted": self.admitted}
