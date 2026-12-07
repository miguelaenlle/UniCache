"""Shortest estimated prefill first, with a cache-hit estimate and aging.

Long prompts in this traffic often repeat exactly (same length across sessions),
which means they share a prefix and hit the cache if it is still resident. A
prompt is treated as cached when its exact length, or an earlier prompt of the
same session, was admitted recently, measured in prompt tokens admitted since
(the LRU cache holds roughly 208k tokens). Cached prompts are cheap, so they go
early, before their blocks are evicted. Among identical uncached prompts only
the first is tried in a pass, so the others can reuse it in the next pass.
"""
from kvpolicy.sched_api import SchedPolicy as Base

AGE_TOKENS_PER_MS = 0.0
CACHE_TOKENS = 150000      # admitted tokens after which a prefix is assumed evicted
HIT_COST = 0.0           # fraction of a cached prompt still computed
MIN_LEN = 1024             # only track prompts at least this long
HOLD_LEN = 8192            # uncached prompts this long wait for a quieter batch...
HOLD_RUNNING = 16          # ...of at most this many running requests...
HOLD_MS = 6000.0          # ...but never longer than this


class SchedPolicy(Base):
    def __init__(self, **params):
        self.admitted = 0          # running total of prompt tokens admitted
        self.last_len = {}         # prompt length -> self.admitted when last admitted
        self.last_sess = {}        # session -> (prompt length, self.admitted)
        self.prev = {}             # request -> (session, prompt length) from last pass
        self.est_hits = 0
        self.est_miss = 0

    def _cached(self, w):
        p = w.prompt_tokens
        if p < MIN_LEN or w.preempted:
            return False
        t = self.last_len.get(p)
        if t is not None and self.admitted - t < CACHE_TOKENS:
            return True
        s = self.last_sess.get(w.session)
        return s is not None and s[0] <= p and self.admitted - s[1] < CACHE_TOKENS

    def order(self, waiting, running, now):
        # requests that left the queue since last pass were admitted
        cur = {w.request for w in waiting}
        for r, (sess, p) in self.prev.items():
            if r not in cur:
                self.admitted += p
                if p >= MIN_LEN:
                    self.last_len[p] = self.admitted
                    self.last_sess[sess] = (p, self.admitted)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}

        a = AGE_TOKENS_PER_MS
        keys = []
        firsts = set()
        tail = []
        for i, w in enumerate(waiting):
            cost = w.prompt_tokens - w.computed_tokens
            if self._cached(w):
                cost = cost * HIT_COST
            elif w.prompt_tokens >= MIN_LEN:
                if (w.prompt_tokens >= HOLD_LEN and running > HOLD_RUNNING
                        and now - w.first_seen < HOLD_MS):
                    continue
                if w.prompt_tokens in firsts:
                    tail.append(i)
                    continue
                firsts.add(w.prompt_tokens)
            keys.append((cost - a * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys] + tail

    def stats(self):
        return {"admitted_tokens": self.admitted, "lengths_tracked": len(self.last_len)}
