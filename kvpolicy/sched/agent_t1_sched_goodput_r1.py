"""Cache-aware shortest-remaining-work first, with deadline triage.

Each waiting request's work is estimated as the prompt tokens it is unlikely to
find in the cache: if its session was admitted recently (fewer than
CACHE_TOKENS prompt tokens admitted since), the previous prompt is assumed
cached. Smallest estimated work goes first. A request that has already waited
past the TTFT deadline cannot count towards goodput, so it goes to the back.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, cache_tokens=150000, deadline_ms=2000.0, slack_ms=0.0,
                 age_tokens_per_s=0.0, max_running=12, max_prefill=4096,
                 hold_late=True, late_running=0, **params):
        self.late_running = int(late_running)
        self.hold_late = bool(hold_late)
        self.max_running = int(max_running)
        self.max_prefill = float(max_prefill)
        self.cache_tokens = float(cache_tokens)
        self.deadline = float(deadline_ms) - float(slack_ms)
        self.age = float(age_tokens_per_s) / 1000.0
        self.sess = {}          # session -> (prompt_tokens, admitted counter)
        self.admitted = 0.0     # cumulative prompt tokens admitted
        self.prev = {}          # request -> (session, prompt_tokens) last shown
        self.n_admit = 0
        self.n_known = 0
        self.n_late = 0
        self.calls = 0

    def est(self, w):
        p = w.prompt_tokens
        s = self.sess.get(w.session) if w.session is not None else None
        if s is None or self.admitted - s[1] > self.cache_tokens or s[0] > p:
            return p
        return p - s[0]

    def order(self, waiting, running, now):
        self.calls += 1
        cur = {w.request for w in waiting}
        for r, (sess, p) in self.prev.items():
            if r not in cur:  # admitted since last pass
                self.admitted += p
                self.n_admit += 1
                if sess is not None:
                    if sess in self.sess:
                        self.n_known += 1
                    self.sess[sess] = (p, self.admitted)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        dl, age = self.deadline, self.age

        def key(i):
            w = waiting[i]
            waited = now - w.first_seen
            late = 1 if (waited > dl and not w.preempted) else 0
            return (late, self.est(w) - age * waited, i)

        ranked = sorted(range(len(waiting)), key=key)
        out, n, budget = [], running, self.max_prefill
        for i in ranked:
            if n >= self.max_running:
                break
            if self.hold_late and key(i)[0] and (out or n >= self.late_running):
                break
            e = self.est(waiting[i])
            if out and e > budget:
                break
            out.append(i)
            n += 1
            budget -= e
        return out

    def stats(self):
        return {"calls": self.calls, "admitted": self.n_admit,
                "known_session": self.n_known, "sessions": len(self.sess)}
