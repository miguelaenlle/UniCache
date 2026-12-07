"""First come, first served, with hot follow-ups first and a small length bonus.

Order:
  1. preempted requests (they have already started; vLLM's own rule);
  2. hot follow-ups: requests whose session had a request admitted within
     HOT_MS. Under load the cache turns over in a few minutes, so only then is
     the session's (usually long) prefix likely still cached; a hit avoids a
     long prefill that would stall every running request. The window expires on
     its own, so this cannot delay others by more than HOT_MS of arrivals;
  3. everyone else by the time they were first seen minus a capped bonus for
     long prompts (in this workload long prompts tend to finish sooner, short
     prompts are mostly long generations). The cap bounds how far anyone is
     overtaken, keeping the tail close to FCFS.
"""
from kvpolicy.sched_api import SchedPolicy as Base

HOT_MS = 450_000.0
GUARD_MS = 850_000.0         # waited this long: first, oldest first
WARM_BONUS_MS = 200_000.0     # session seen before but no longer hot
LEN_BONUS_MS = 200_000.0   # at LEN_FULL prompt tokens and above
LEN_FULL = 8192.0


class SchedPolicy(Base):
    def __init__(self, **params):
        self.admitted_at = {}   # session -> engine clock when its last request was admitted
        self.prev = {}          # request -> session, for requests shown last pass
        self.calls = 0
        self.hot_seen = 0

    def order(self, waiting, running, now):
        self.calls += 1
        cur = set()
        for w in waiting:
            cur.add(w.request)
        for req, sess in self.prev.items():
            if req not in cur and sess is not None:
                self.admitted_at[sess] = now
        self.prev = {w.request: w.session for w in waiting}

        hot_cut = now - HOT_MS
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-2e18, i))
                continue
            if now - w.first_seen >= GUARD_MS:
                keys.append((-1.5e18 + w.first_seen, i))
                continue
            t = self.admitted_at.get(w.session)
            if t is not None and t >= hot_cut:
                self.hot_seen += 1
                keys.append((-1e18 - t, i))
                continue
            k = w.first_seen - LEN_BONUS_MS * min(w.prompt_tokens / LEN_FULL, 1.0)
            if t is not None:
                k -= WARM_BONUS_MS
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "hot_seen": self.hot_seen,
                "sessions_admitted": len(self.admitted_at)}
