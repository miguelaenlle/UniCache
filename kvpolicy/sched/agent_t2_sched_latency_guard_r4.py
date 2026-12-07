"""Shortest predicted job first, with aging and a hard wait cap.

The server is nearly always at its 32-request limit, so a request's cost is mostly
the slot time it holds while decoding. Output length is unknown, but a session's
next prompt extends the previous one by (previous output + new user message), so
the per-session prompt growth is a proxy for its output length. Cost =
OUT_W * predicted output + uncached prompt tokens (prompt minus the session's last
admitted prompt, if recent). Key = cost - AGE tokens per second waited; requests
waiting beyond MAX_WAIT_MS go first in arrival order, protecting the TTFT tail.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, out_w=0.0, unc_w=0.0, tot_w=-1.0, new_out=0, age_tokens_per_s=250.0, max_wait_ms=13000.0,
                 stale_ms=60000.0, ema=0.5, **params):
        self.out_w = float(out_w)
        self.unc_w = float(unc_w)
        self.tot_w = float(tot_w)
        self.new_out = new_out          # predicted output for a session's first turn (None: global mean)
        self.age = float(age_tokens_per_s) / 1000.0
        self.max_wait = float(max_wait_ms)
        self.stale = float(stale_ms)
        self.ema = float(ema)
        self.admitted = {}  # session -> (prompt_tokens, time) of last admitted request
        self.lastp = {}     # session -> prompt_tokens of last request seen
        self.est = {}       # session -> EMA of prompt growth
        self.prev = {}      # request -> (session, prompt_tokens) waiting last pass
        self.gsum = 0.0
        self.gn = 0
        self.calls = 0
        self.urgent = 0
        self.npre = 0
        self.low_run = 0
        self.qpasses = 0

    def order(self, waiting, running, now):
        self.calls += 1
        prev = self.prev
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
            if w.preempted and w.request not in prev:
                self.npre += 1
            if w.request in prev or w.session is None:
                continue
            lp = self.lastp.get(w.session)
            if lp is not None and w.prompt_tokens > lp:
                d = w.prompt_tokens - lp
                e = self.est.get(w.session)
                self.est[w.session] = d if e is None else e + self.ema * (d - e)
                self.gsum += d
                self.gn += 1
            self.lastp[w.session] = w.prompt_tokens
        for r, (s, p) in prev.items():
            if r not in cur and s is not None:
                self.admitted[s] = (p, now)
        self.prev = cur
        if waiting:
            self.qpasses += 1
            if running < 32:
                self.low_run += 1

        gmean = self.gsum / self.gn if self.gn else 100.0
        new_out = gmean if self.new_out is None else float(self.new_out)
        urgent, rest = [], []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited >= self.max_wait:
                urgent.append(i)
                continue
            cost = w.prompt_tokens - w.computed_tokens
            out = new_out
            if w.session is not None:
                out = self.est.get(w.session, new_out)
                if not w.preempted:
                    h = self.admitted.get(w.session)
                    if h is not None and now - h[1] < self.stale and h[0] <= w.prompt_tokens:
                        cost -= h[0]
            rest.append((self.out_w * out + self.unc_w * cost + self.tot_w * w.prompt_tokens
                         - self.age * waited, i))
        if urgent:
            self.urgent += 1
            urgent.sort(key=lambda i: waiting[i].first_seen)
        rest.sort()
        return urgent + [i for _, i in rest]

    def stats(self):
        return {"calls": self.calls, "urgent_passes": self.urgent, "preempted": self.npre,
                "passes_with_queue": self.qpasses, "queue_and_not_full": self.low_run,
                "growth_mean": self.gsum / self.gn if self.gn else None}
