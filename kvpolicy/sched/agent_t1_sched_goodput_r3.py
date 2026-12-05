"""Deadline-aware shortest-estimated-work first.

Each waiting request's uncomputed work is estimated as its prompt minus the
prefix its session probably still has cached (the previous prompt of the same
session, if seen recently). Requests that can still meet the 2 s TTFT target go
first, cheapest first; requests that have already missed it go last, oldest first.
"""
from kvpolicy.sched_api import SchedPolicy as Base

TTFT_MS = 2000.0


class SchedPolicy(Base):
    def __init__(self, cache_ttl_ms=200000, out_est=200, late_ms=1400.0, budget=2048,
                 max_running=32, hold_late=True, big_tokens=4096, big_running=16,
                 gather_ms=1100.0, **params):
        self.hold_late = hold_late
        self.late_ids = set()
        self.budget = budget
        self.max_running = max_running
        self.gather = float(gather_ms)
        self.prev = None
        self.prev_now = 0.0
        self.pass_ms = {}
        self.clock = 0         # prompt tokens admitted so far: an LRU-age proxy
        self.out_est = out_est
        self.big = big_tokens
        self.big_running = big_running
        self.admitted = set()
        self.work_hist = {}
        self.ttl = float(cache_ttl_ms)
        self.late = float(late_ms)
        self.last = {}      # session -> (prompt_tokens, time last seen)
        self.seen = {}      # request -> estimated cached tokens
        self.calls = 0
        self.late_admits = 0
        self.n_req = 0
        self.n_hitest = 0

    def _cached(self, w, now):
        c = self.seen.get(w.request)
        if c is None:
            c = 0
            prev = self.last.get(w.session) if w.session is not None else None
            if prev is not None and self.clock - prev[1] < self.ttl and prev[0] <= w.prompt_tokens:
                c = prev[0]
                self.n_hitest += 1
            self.n_req += 1
            self.seen[w.request] = c
            if w.session is not None:
                self.last[w.session] = (w.prompt_tokens, self.clock)
        if w.preempted:
            return 0
        return c

    def order(self, waiting, running, now):
        self.calls += 1
        fresh, late = [], []
        for i, w in enumerate(waiting):
            work = w.prompt_tokens - max(w.computed_tokens, self._cached(w, now))
            age = now - w.first_seen
            if age > self.late:
                late.append((w.first_seen, i))
                self.late_ids.add(w.request)
            else:
                fresh.append((work, i))
        fresh.sort()
        late.sort()
        if len(self.seen) > 50000:
            self.seen.clear()
        if self.prev is not None and running > 0:
            pr, pw = self.prev
            wb = 0 if pw == 0 else 1 if pw < 512 else 2 if pw < 2048 else 3 if pw < 8192 else 4
            k = "r%d_w%d" % (min(pr // 8, 3), wb)
            s = self.pass_ms.setdefault(k, [0, 0.0])
            s[0] += 1
            s[1] += now - self.prev_now
        self.prev_now = now
        adm = 0
        if running > 0 and fresh and now - min(waiting[i].first_seen for _, i in fresh) < self.gather:
            self.prev = (running, 0)
            return []
        out, budget, slots = [], self.budget, self.max_running - running
        tail = [] if self.hold_late else [(waiting[i].prompt_tokens, i) for _, i in late]
        for work, i in fresh + tail:
            if slots <= 0 or (out and work > budget):
                break
            if work > self.big and running > self.big_running:
                continue
            out.append(i)
            budget -= work
            slots -= 1
            if slots >= 0:
                adm += work
            r = waiting[i].request
            if r not in self.admitted:
                self.admitted.add(r)
                self.clock += work + self.out_est
                b = min(work // 1024, 8)
                self.work_hist[b] = self.work_hist.get(b, 0) + 1
        self.prev = (running, adm)
        return out

    def stats(self):
        return {"calls": self.calls, "requests": self.n_req, "hit_estimates": self.n_hitest,
                "sessions": len(self.last), "late_requests": len(self.late_ids),
                "admitted_by_est_work_k": dict(sorted(self.work_hist.items())),
                "pass_ms": {k: [v[0], round(v[1] / v[0], 1)] for k, v in sorted(self.pass_ms.items())}}
