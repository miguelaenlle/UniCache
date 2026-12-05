"""Shortest estimated uncached work first, with aging.

The policy cannot see the cache, so it models it. A session's later request
extends its earlier prompt, and the server evicts the least recently used idle
blocks, so a session's last prompt is still cached as long as the sessions
touched after it fit in the cache alongside it. Sessions are kept in the order
they were last admitted; walking back from the most recent, the ones whose
prompts fit within CACHE_TOKENS are taken as cached. A request's work is its
prompt minus that cached prefix; smallest work minus an aging credit for time
waited goes first.
"""
from collections import OrderedDict

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=400.0, cache_tokens=240000.0, save=1.5, new_weight=1.0, deadline_ms=1600.0, **params):
        self.deadline = float(deadline_ms)
        self.save = float(save)
        self.new_w = float(new_weight)
        self.age = float(age_tokens_per_s) / 1000.0
        self.cap = float(cache_tokens)
        self.lru = OrderedDict()   # session -> last admitted prompt length, oldest first
        self.prev = {}             # request -> Waiting seen last pass
        self.calls = 0
        self.cached_sessions = 0
        self.run_hist = [0] * 9
        self.adm = [0, 0]      # admitted: new sessions, later turns
        self.late = [0, 0]     # of those, admitted after waiting > 1.5 s

    def order(self, waiting, running, now):
        self.calls += 1
        b = min(running // 4, 8)
        self.run_hist[b] += 1
        cur = {w.request: w for w in waiting}
        # requests that left the queue were admitted: their session is now most recent
        lru = self.lru
        for r, w in self.prev.items():
            if r not in cur and w.session is not None:
                k = 0 if w.session not in lru else 1
                self.adm[k] += 1
                if now - w.first_seen > 1500:
                    self.late[k] += 1
                lru[w.session] = w.prompt_tokens
                lru.move_to_end(w.session)
        self.prev = cur

        # sessions waiting now whose prefix is likely still cached
        want = {w.session for w in waiting if w.session in lru}
        cached = {}
        if want:
            room = self.cap
            for s in reversed(lru):
                n = lru[s]
                if s in want:
                    cached[s] = n if n <= room else max(room, 0.0)
                room -= n
                if room <= 0:
                    break
        self.cached_sessions += len(cached)

        age = self.age
        keys = []
        for i, w in enumerate(waiting):
            work = w.prompt_tokens - w.computed_tokens
            if w.session not in lru:
                work *= self.new_w     # a new session's first turn
            elif not w.preempted:
                c = cached.get(w.session, 0)
                if 0 < c <= w.prompt_tokens:
                    work = w.prompt_tokens - c - self.save * c
            waited = now - w.first_seen
            if waited > self.deadline and w.session not in lru:
                work -= 1e6    # close to missing its first-token target: go first
            keys.append((work - age * waited, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "running_by_4": self.run_hist,
                "admitted_new_later": self.adm, "late_new_later": self.late,"cached_sessions_per_call": self.cached_sessions / max(self.calls, 1)}
