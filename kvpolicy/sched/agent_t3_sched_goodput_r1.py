"""Deadline-aware, cache-aware admission order.

Requests that can still meet the 2 s time-to-first-token target go first,
cheapest estimated prefill first (a session's later turns reuse the prefix
cached by its earlier prompt). Requests that have already waited too long to
make it are held back while savable work exists; they go last, oldest first.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, deadline_ms=2000.0, margin_ms=300.0, hold_hopeless=True,
                 cache_ttl_ms=60000.0, age_tokens_per_s=1e6,
                 ms_per_token=0.5, **params):
        self.deadline = float(deadline_ms)
        self.margin = float(margin_ms)
        self.hold = bool(hold_hopeless)
        self.ttl = float(cache_ttl_ms)
        self.age = float(age_tokens_per_s) / 1000.0
        self.kpt = float(ms_per_token)
        self.last = {}          # session -> (prompt_tokens, time seen)
        self.seen = set()
        self.calls = 0
        self.hopeless = 0
        self.repeat = 0
        self.ngood = [0] * 6
        self.run_hist = [0] * 5
        self.bad_only = [0] * 5

    def _cost(self, w, now):
        need = w.prompt_tokens - w.computed_tokens
        prev = self.last.get(w.session) if w.session is not None else None
        if prev is not None and not w.preempted and now - prev[1] < self.ttl:
            need -= min(prev[0], w.prompt_tokens)
        return max(need, 1)

    def order(self, waiting, running, now):
        self.calls += 1
        good, bad = [], []
        for i, w in enumerate(waiting):
            if w.request not in self.seen:
                self.seen.add(w.request)
                if w.session is not None and w.session in self.last:
                    self.repeat += 1
            waited = now - w.first_seen
            cost = self._cost(w, now)
            if waited + self.margin + self.kpt * cost < self.deadline:
                good.append((cost - self.age * waited, i))
            else:
                bad.append(i)
        good.sort()
        out = [i for _, i in good]
        g = min(len(good), 5)
        self.ngood[g] += 1
        if good:
            self.run_hist[running // 8] += 1
        if bad:
            self.hopeless += len(bad)
            if not good:
                self.bad_only[running // 8] += 1
            if not self.hold:
                out += bad
        # remember prompts as candidates for prefix reuse
        for w in waiting:
            if w.session is not None:
                p = self.last.get(w.session)
                if p is None or p[0] < w.prompt_tokens:
                    self.last[w.session] = (w.prompt_tokens, now)
        return out

    def stats(self):
        return {"calls": self.calls, "requests": len(self.seen),
                "repeat_session_requests": self.repeat,
                "hopeless_entries": self.hopeless, "sessions": len(self.last),
                "ngood_hist": self.ngood, "running_when_good": self.run_hist,
                "running_when_bad_only": self.bad_only}
