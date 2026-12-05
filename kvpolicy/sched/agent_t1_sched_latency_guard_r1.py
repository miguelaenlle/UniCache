"""Shortest estimated uncached work first, with aging.

Each session's later prompts extend its earlier ones, so its next request finds
the earlier prompt cached unless LRU has evicted it. The policy mirrors the LRU
cache: sessions ordered by when they were last admitted, each holding its last
prompt. The most recent `running` admissions are pinned (still running); the
rest compete for what is left, newest first. A waiting request's prefix counts
as cached if its session falls inside that space (scaled by `fit`).
The key is estimated uncached work minus an aging credit for time waited;
smallest key goes first.
"""
from collections import OrderedDict, deque
from kvpolicy.sched_api import SchedPolicy as Base

CACHE_TOKENS = 12999 * 16


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=300.0, fit=1.0, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.fit = float(fit)
        self.lru = OrderedDict()   # session -> last prompt tokens, oldest first
        self.recent = deque(maxlen=64)  # prompt tokens of recent admissions
        self.prev = {}             # request -> (session, prompt_tokens)
        self.calls = 0
        self.est_cached = 0
        self.est_total = 0

    def order(self, waiting, running, now):
        self.calls += 1
        cur = {w.request for w in waiting}
        lru = self.lru
        for r, (s, p) in self.prev.items():
            if r not in cur:
                self.recent.append(p)
                if s is not None:
                    lru[s] = p
                    lru.move_to_end(s)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}

        pinned = 0
        n = min(running, len(self.recent))
        for k in range(1, n + 1):
            pinned += self.recent[-k]
        room = self.fit * (CACHE_TOKENS - pinned)
        cached = {}
        skip = n   # most recent n sessions are running, so pinned not idle
        for s in reversed(lru):
            p = lru[s]
            if skip > 0:
                skip -= 1
                cached[s] = p
                continue
            room -= p
            if room < 0:
                break
            cached[s] = p

        age = self.age
        keys = []
        for i, w in enumerate(waiting):
            u = w.prompt_tokens - w.computed_tokens
            c = cached.get(w.session) if not w.preempted else None
            if c is not None:
                u -= min(c, u)
                self.est_cached += 1
            self.est_total += 1
            keys.append((u - age * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.lru),
                "est_cached_share": round(self.est_cached / max(1, self.est_total), 3)}
