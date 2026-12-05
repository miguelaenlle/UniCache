"""Shortest estimated uncached work first, with aging.

The policy cannot see the cache, so it estimates it. For each session it
remembers the prompt length of its last admitted request and how many new
(uncached) tokens the server had allocated by then. If fewer than
CACHE_TOKENS new tokens were allocated since, the session's prefix is assumed
still cached (LRU), and only the extension counts as work.

Key = estimated uncached tokens - AGE tokens per ms waited; smallest first.
Requests waiting longer than MAX_WAIT_MS go first, oldest first, to protect
the tail.
"""
from kvpolicy.sched_api import SchedPolicy as Base

CACHE_TOKENS = 12999 * 16


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=1000.0, max_wait_ms=4000.0,
                 cache_frac=1.2, reuse=2.0, **params):
        self.reuse = float(reuse)
        self.age = float(age_tokens_per_s) / 1000.0
        self.max_wait = float(max_wait_ms)
        self.horizon = CACHE_TOKENS * float(cache_frac)
        self.sess = {}       # session -> (prompt_tokens, alloc counter at admission)
        self.alloc = 0.0     # cumulative estimated new tokens admitted
        self.prev = {}       # request -> (session, prompt, est new tokens)
        self.calls = 0
        self.est_hits = 0
        self.admitted = 0

    def _new_tokens(self, w):
        if w.preempted:
            return w.prompt_tokens
        s = self.sess.get(w.session) if w.session is not None else None
        if s is None or self.alloc - s[1] > self.horizon or s[0] > w.prompt_tokens:
            return w.prompt_tokens
        return w.prompt_tokens - s[0]

    def order(self, waiting, running, now):
        self.calls += 1
        cur = {w.request for w in waiting}
        # Requests that left the queue were admitted.
        for r, (sess, p, n) in self.prev.items():
            if r not in cur:
                self.alloc += n
                self.admitted += 1
                if n < p:
                    self.est_hits += 1
                if sess is not None:
                    self.sess[sess] = (p, self.alloc)
        keys = []
        prev = {}
        for i, w in enumerate(waiting):
            n = self._new_tokens(w)
            prev[w.request] = (w.session, w.prompt_tokens, n)
            waited = now - w.first_seen
            if waited > self.max_wait:
                keys.append((0, -waited, i))
            else:
                keys.append((1, n - self.reuse * (w.prompt_tokens - n)
                             - self.age * waited, i))
        self.prev = prev
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        return {"calls": self.calls, "admitted": self.admitted,
                "est_hits": self.est_hits, "sessions": len(self.sess)}
