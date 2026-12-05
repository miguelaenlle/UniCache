"""Shortest estimated uncached prefill first.

A session's later prompts extend its earlier ones, so the part of a prompt we
expect to compute is prompt_tokens minus the prompt this session last had
admitted, if that prefix is likely still cached. The cache is LRU, so we model
it by volume: `alloc` counts the tokens newly allocated by admissions so far;
a session's prefix is assumed still cached while fewer than CACHE_TOKENS have
been allocated since its last admission.
Key = estimated uncached tokens; smallest goes first (no aging: under this load
any pull back toward arrival order costs more than it saves).
"""
from kvpolicy.sched_api import SchedPolicy as Base

CACHE_TOKENS = 64000.0
OUT_TOKENS = 0.0    # assumed decode tokens per request, added to allocation volume


class SchedPolicy(Base):
    def __init__(self, cache_tokens=CACHE_TOKENS, out_tokens=OUT_TOKENS, **params):
        self.cap = float(cache_tokens)
        self.out = float(out_tokens)
        self.alloc = 0.0
        self.sess = {}       # session -> (cached prompt length, alloc at its admission)
        self.prev = {}       # request -> (session, prompt_tokens, est. work) seen last pass
        self.n_calls = 0

    def _work(self, w):
        work = w.prompt_tokens - w.computed_tokens
        if not w.preempted and w.session is not None:
            e = self.sess.get(w.session)
            if e is not None and self.alloc - e[1] < self.cap and e[0] <= w.prompt_tokens:
                work -= e[0]
        return work

    def order(self, waiting, running, now):
        self.n_calls += 1
        prev = self.prev
        cur = {}
        keys = []
        for i, w in enumerate(waiting):
            r = w.request
            work = self._work(w)
            cur[r] = (w.session, w.prompt_tokens, work)
            keys.append((work, i))
        # requests that left the queue since last pass were admitted
        for r, (s, p, work) in prev.items():
            if r not in cur:
                self.alloc += work + self.out
                if s is not None:
                    self.sess[s] = (p, self.alloc)
        self.prev = cur
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.n_calls, "sessions": len(self.sess), "alloc": self.alloc}
