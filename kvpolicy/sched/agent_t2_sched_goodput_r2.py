"""Deadline-aware, cache-aware ordering for goodput.

A request still inside its 2 s TTFT budget is "live"; one past it is already
lost for goodput, so it goes to the back (cheapest first, so it frees the
server soon). Live requests go cheapest first, where cost is the prompt
tokens we expect to miss the cache: a session's last admitted prompt is
assumed cached unless enough new tokens have been admitted since to have
pushed it out of the LRU cache.
"""
from kvpolicy.sched_api import SchedPolicy as Base

DEADLINE_MS = 2000.0
CACHE_TOKENS = 7999 * 16


class SchedPolicy(Base):
    def __init__(self, deadline_ms=DEADLINE_MS, slack_ms=150.0, ms_per_tok=0.0, evict_frac=0.6,
                 dead_sjf=True, age_tokens_per_ms=2.5,
                 hold_dead=False, cap_tokens=4096, **params):
        self.cap = int(cap_tokens)
        self.age = float(age_tokens_per_ms)
        self.ms_per_tok = float(ms_per_tok)
        self.hold_dead = hold_dead
        self.deadline = float(deadline_ms) - float(slack_ms)
        self.horizon = CACHE_TOKENS * float(evict_frac)
        self.dead_sjf = dead_sjf
        self.last = {}          # session -> (prompt admitted, inserted counter then)
        self.prev = {}          # request -> (session, prompt, est miss) waiting last pass
        self.inserted = 0.0     # estimated tokens written into the cache so far
        self.calls = 0
        self.admitted = 0
        self.stale = 0

    def _miss(self, w):
        e = self.last.get(w.session) if w.session is not None else None
        if e is None:
            return w.prompt_tokens
        if self.inserted - e[1] > self.horizon:
            return w.prompt_tokens
        return w.prompt_tokens - min(e[0], w.prompt_tokens)

    def order(self, waiting, running, now):
        self.calls += 1
        cur = {}
        for w in waiting:
            cur[w.request] = w
        # Requests that left the queue since last pass were admitted.
        for r, (s, p, m) in self.prev.items():
            if r not in cur:
                self.admitted += 1
                self.inserted += m
                if s is not None:
                    self.last[s] = (p, self.inserted)
        live, dead = [], []
        prev = {}
        for i, w in enumerate(waiting):
            m = w.prompt_tokens if w.preempted else self._miss(w)
            prev[w.request] = (w.session, w.prompt_tokens, m)
            age = now - w.first_seen
            if age > self.deadline - self.ms_per_tok * m and not w.preempted:
                dead.append((m if self.dead_sjf else 0, i))
            else:
                live.append((m - self.age * age, i))
        self.prev = prev
        live.sort()
        dead.sort()
        out = [i for _, i in live]
        if not (self.hold_dead and live):
            out += [i for _, i in dead]
        if self.cap and running:
            # Bound new prefill per pass so running requests keep their pace.
            budget, n = self.cap, 0
            for i in out:
                budget -= self.prev[waiting[i].request][2]
                if budget < 0 and n:
                    break
                n += 1
            return out[:n]
        return out

    def stats(self):
        return {"calls": self.calls, "admitted": self.admitted,
                "inserted_tokens": int(self.inserted), "sessions": len(self.last)}
