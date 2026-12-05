"""Shortest predicted job first, with aging.

The server is nearly always full (32 running), so a request's cost is mostly the
slot time it holds while decoding. A session's next prompt extends the previous
one by roughly (previous output + new user message), and that growth is strongly
correlated from turn to turn, so the last growth predicts the next output length.
Requests with no history get the running mean growth. Uncached prompt tokens
(beyond the session's previous prompt, which is probably still cached) add a
small prefill cost. Waiting earns an aging credit so nothing starves.
"""
from kvpolicy.sched_api import SchedPolicy as Base

AGE_TOKENS_PER_S = 30.0   # predicted-output tokens forgiven per second waited
PRED_W = 1.0
PREFILL_W = 0.0           # cost of one uncached prompt token, in output tokens
SHRINK = 0.8              # weight on the session's own last growth vs the mean
CACHE_TTL_MS = 120000.0
MAX_RUNNING = 32
BATCH_SLOTS = 4           # hold admissions until this many slots are free...
HOLD_MAX_MS = 450.0  # ...or we have been holding this long


class SchedPolicy(Base):
    def __init__(self, **params):
        self.age = AGE_TOKENS_PER_S / 1000.0
        # session -> [current request, its prompt tokens, cached prefix, time, last growth]
        self.sess = {}
        self.grow_sum = 300.0
        self.grow_n = 1
        self.calls = 0
        self.predicted = 0
        self.prev = {}
        self.tprev = 0.0
        self.rprev = 0
        self.dt_sum = [0.0] * 5
        self.dt_n = [0] * 5
        self.run_dt = [0.0] * 5
        self.run_n = [0] * 5
        self.tab = {}
        self.held = 0
        self.hold_start = None

    def order(self, waiting, running, now):
        self.calls += 1
        sess = self.sess
        age = self.age
        mean = self.grow_sum / self.grow_n
        keys = []
        for i, w in enumerate(waiting):
            p = w.prompt_tokens
            s = w.session
            pred = mean
            uncached = p
            if s is not None:
                e = sess.get(s)
                if e is None:
                    e = sess[s] = [w.request, p, 0, now, None]
                elif e[0] != w.request:
                    d = p - e[1]
                    if d >= 0:
                        e[2] = e[1] if now - e[3] < CACHE_TTL_MS else 0
                        e[4] = d
                        self.grow_sum += d
                        self.grow_n += 1
                        self.predicted += 1
                    else:
                        e[2] = 0
                        e[4] = None
                    e[0], e[1], e[3] = w.request, p, now
                else:
                    e[3] = now
                if e[4] is not None:
                    pred = SHRINK * e[4] + (1.0 - SHRINK) * mean
                if not w.preempted:
                    uncached = p - e[2]
            keys.append((PRED_W * pred + PREFILL_W * uncached - age * (now - w.first_seen), i))
        keys.sort()
        cur = {}
        for w in waiting:
            cur[w.request] = w.prompt_tokens
        adm = 0
        cnt = 0
        for r, t in self.prev.items():
            if r not in cur:
                adm += t
                cnt += 1
        dt = now - self.tprev
        if dt < 2000.0:
            b = 0 if cnt == 0 else 1 if adm < 512 else 2 if adm < 2048 else 3 if adm < 4096 else 4
            self.dt_sum[b] += dt
            self.dt_n[b] += 1
            if cnt:
                k = (min(cnt, 4), 0 if adm < 256 else 1 if adm < 512 else 2 if adm < 1024
                     else 3 if adm < 2048 else 4 if adm < 4096 else 5)
                t = self.tab.get(k)
                if t is None:
                    t = self.tab[k] = [0.0, 0]
                t[0] += dt
                t[1] += 1
            self.run_dt[min(self.rprev, 32) // 8] += dt
            self.run_n[min(self.rprev, 32) // 8] += 1
        self.prev = cur
        self.tprev = now
        self.rprev = running
        free = MAX_RUNNING - running
        if 0 < free < min(BATCH_SLOTS, len(waiting) + 1) and not any(w.preempted for w in waiting):
            if self.hold_start is None:
                self.hold_start = now
            if now - self.hold_start < HOLD_MAX_MS:
                self.held += 1
                return []
        self.hold_start = None
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "held": self.held,"sessions": len(self.sess), "predicted": self.predicted,
                "mean_growth": round(self.grow_sum / self.grow_n, 1),
                "dt_by_admitted": [round(s / n, 1) if n else 0 for s, n in zip(self.dt_sum, self.dt_n)],
                "dt_n": self.dt_n,
                "dt_by_running": [round(s / n, 1) if n else 0 for s, n in zip(self.run_dt, self.run_n)],
                "run_n": self.run_n,
                "tab": sorted("%d,%d:%.0f/%d" % (k[0], k[1], v[0] / v[1], v[1])
                              for k, v in self.tab.items())}
