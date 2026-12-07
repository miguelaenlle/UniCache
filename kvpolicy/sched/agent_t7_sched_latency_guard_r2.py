"""Queue order, nudged toward sessions that turn around quickly.

When the batch is full, a slot frees only when a request finishes, so the job
size that matters is time in the batch, not prompt length. We cannot see
completions, but a session's next request arrives some time after its previous
one was admitted; the per-session EWMA of that gap is a (noisy) proxy for
service time. Key = first_seen + gamma * min(predicted gap, cap); ties keep
queue order. The bounded shift keeps the tail close to FCFS.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, gamma=0.06, cap_ms=20000.0, ewma=0.3, guard_ms=1e12, **params):
        self.guard = float(guard_ms)
        self.gamma = float(gamma)
        self.cap = float(cap_ms)
        self.a = float(ewma)
        self.admit_t = {}     # session -> time its last request was admitted
        self.pred = {}        # session -> EWMA of admit-to-next-arrival gap (ms)
        self.seen = set()
        self.prev = {}
        self.gsum = 0.0
        self.gn = 0

    def order(self, waiting, running, now):
        cur = {}
        for w in waiting:
            cur[w.request] = w.session
            if w.request not in self.seen:
                self.seen.add(w.request)
                t = self.admit_t.get(w.session)
                if t is not None:
                    g = min(w.first_seen - t, self.cap)
                    p = self.pred.get(w.session)
                    self.pred[w.session] = g if p is None else p + self.a * (g - p)
                    self.gsum += g
                    self.gn += 1
        for r, s in self.prev.items():
            if r not in cur:
                self.admit_t[s] = now
        self.prev = cur
        n = len(waiting)
        if n < 2:
            return list(range(n))
        default = self.gsum / self.gn if self.gn else self.cap / 2
        gm = self.gamma
        old = now - self.guard
        keys = sorted((w.first_seen - (1e12 if w.first_seen < old else
                                       -gm * self.pred.get(w.session, default)), i)
                      for i, w in enumerate(waiting))
        return [i for _, i in keys]

    def stats(self):
        return {"mean_gap_ms": self.gsum / self.gn if self.gn else 0, "sessions": len(self.pred)}
