"""Shortest predicted job first, with a guard on the tail.

When requests queue the batch is full (32 running), so a freed slot goes to
whichever request we put first, and a request holds its slot mostly while it
decodes. Shortest-job-first on decode length minimises mean latency, but the
length is not given, so we predict it.

A session's next prompt extends its last one by that turn's output plus the
new user message, so the growth between turns bounds the previous output. We
predict a session's next output as a running mean of that growth; a session
with no history gets PRIOR_OUT. A session's likely-cached prefix is its last
admitted prompt, unless the cache has since taken in about its capacity of new
tokens; the rest of the prompt is prefill work, weighted by PREFILL_W.

Key = predicted output + PREFILL_W * uncached prompt - aging; smallest first.
Anyone who has waited CAP_MS goes first, oldest first.
"""
from kvpolicy.sched_api import SchedPolicy as Base

PRIOR_OUT = 400.0       # predicted output tokens for a session with no history
OUT_W = 1.0           # prompt-token equivalents per predicted output token
WARM_WEIGHT = 2.0       # how strongly a likely-cached prefix pulls a request forward
AGE_TOKENS_PER_S = 600.0  # prompt-token equivalents credited per second waited
CAP_MS = 11000.0        # past this wait, a request goes first, oldest first
BATCH = 4             # admit only once this many slots are free...
HOLD_MS = 300.0         # ...or a slot has sat free this long
EMA = 0.5              # weight of the newest growth in a session's prediction
CACHE_TOKENS = 7999 * 16


class SchedPolicy(Base):
    def __init__(self, prior_out=PRIOR_OUT, out_w=OUT_W, warm_weight=WARM_WEIGHT,
                 age_tokens_per_s=AGE_TOKENS_PER_S, cap_ms=CAP_MS, **params):
        self.prior = float(prior_out)
        self.out_w = float(out_w)
        self.warm_w = float(warm_weight)
        self.age = float(age_tokens_per_s) / 1000.0
        self.cap = float(cap_ms)
        self.written = 0.0      # estimated new tokens written to the cache so far
        self.sess_len = {}      # session -> last prompt length seen
        self.sess_at = {}       # session -> self.written when its last prompt was admitted
        self.sess_out = {}      # session -> predicted output tokens
        self.pending = {}       # request -> (session, prompt tokens) while waiting
        self.pred = {}          # request -> predicted output tokens
        self.calls = 0
        self.with_history = 0
        self.preempts = 0
        self.preempt_tokens = 0
        self.run_lo = 0
        self.last_t = None
        self.rg = [0.0] * 7
        self.xtx = [[0.0] * 4 for _ in range(4)]
        self.xty = [0.0] * 4
        self.batch = int(params.get("batch", BATCH))
        self.hold_ms = float(params.get("hold_ms", HOLD_MS))
        self.holds = 0
        self.free_since = None  # when a slot first sat free while we held
        self.buckets = {}
        self.by_n = {}

    def _cached(self, s, prompt):
        prev = self.sess_len.get(s, 0)
        if prev == 0 or prev > prompt or s not in self.sess_at:
            return 0
        if self.written - self.sess_at[s] > CACHE_TOKENS:
            return 0
        return prev

    def _first_sight(self, w):
        s = w.session
        out = self.prior
        if s is not None:
            prev = self.sess_len.get(s, 0)
            if prev and w.prompt_tokens >= prev:
                inc = w.prompt_tokens - prev
                old = self.sess_out.get(s)
                out = inc if old is None else EMA * inc + (1 - EMA) * old
                self.sess_out[s] = out
                self.with_history += 1
        self.pred[w.request] = out
        self.pending[w.request] = (s, w.prompt_tokens)

    def order(self, waiting, running, now):
        self.calls += 1
        pending = self.pending
        live = set()
        for w in waiting:
            live.add(w.request)
            if w.request not in pending:
                self._first_sight(w)
                if w.preempted:
                    self.preempts += 1
                    self.preempt_tokens += w.prompt_tokens
        x = xc = xn = 0
        if len(pending) > len(live):
            for r in [r for r in pending if r not in live]:
                s, p = pending.pop(r)
                self.pred.pop(r, None)
                c = self._cached(s, p) if s is not None else 0
                x += p - c
                xc += c
                xn += 1
                self.written += p - c
                if s is not None:
                    self.sess_len[s] = p
                    self.sess_at[s] = self.written
        if self.last_t is not None and now - self.last_t < 2000:
            y = now - self.last_t
            rg = self.rg
            rg[0] += 1; rg[1] += x; rg[2] += y; rg[3] += x * y; rg[4] += x * x
            if x == 0:
                rg[5] += 1; rg[6] += y
            if xn == 1:
                bu = 0 if x < 64 else 1 if x < 512 else 2 if x < 2048 else 3
                bc = 0 if xc < 64 else 1 if xc < 2048 else 2
                key = "u%d_c%d" % (bu, bc)
                cell = self.buckets.get(key)
                if cell is None:
                    cell = self.buckets[key] = [0, 0.0]
                cell[0] += 1
                cell[1] += y
            if xn:
                cnt = self.by_n.get(min(xn, 5))
                if cnt is None:
                    cnt = self.by_n[min(xn, 5)] = [0, 0.0]
                cnt[0] += 1
                cnt[1] += y
                v = (1.0, x, xc, xn)
                for a in range(4):
                    self.xty[a] += v[a] * y
                    for b in range(4):
                        self.xtx[a][b] += v[a] * v[b]
        self.last_t = now
        n = len(waiting)
        if running < 28 and n >= 4:
            self.run_lo += 1
        free = 32 - running
        if free <= 0:
            self.free_since = None
        elif free < self.batch and running > 0 and n < 32 * 4:
            if self.free_since is None:
                self.free_since = now
            if now - self.free_since < self.hold_ms:
                self.holds += 1
                return []
        if free > 0:
            self.free_since = None
        if n <= 1:
            return list(range(n))
        keys = []
        cap, age, pred = self.cap, self.age, self.pred
        ow, ww = self.out_w, self.warm_w
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited >= cap:
                keys.append((-1e12 + w.first_seen, i))
                continue
            c = 0
            if w.session is not None and not w.preempted:
                c = self._cached(w.session, w.prompt_tokens)
            keys.append((ow * pred[w.request] + w.prompt_tokens - ww * c - age * waited, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        n, sx, sy, sxy, sxx, n0, sy0 = self.rg
        slope = (n * sxy - sx * sy) / max(1e-9, n * sxx - sx * sx)
        m = [row[:] + [self.xty[i]] for i, row in enumerate(self.xtx)]
        k = 4
        for c in range(k):
            p = max(range(c, k), key=lambda r: abs(m[r][c]))
            m[c], m[p] = m[p], m[c]
            if abs(m[c][c]) < 1e-12:
                continue
            for r in range(k):
                if r != c:
                    f = m[r][c] / m[c][c]
                    m[r] = [a - f * b for a, b in zip(m[r], m[c])]
        beta = [m[i][k] / m[i][i] if abs(m[i][i]) > 1e-12 else 0.0 for i in range(k)]
        return {"single_admit_ms_by_uncached_cached":
                    {k: [v[0], round(v[1] / v[0], 1)] for k, v in sorted(self.buckets.items())},
                "admit_ms_by_count": {str(k): [v[0], round(v[1] / v[0], 1)] for k, v in sorted(self.by_n.items())},
                "ols_intercept_uncached_cached_nreq": beta,
                "holds": self.holds,
                "admission_passes": self.xtx[0][0],
                "admission_pass_mean_ms": self.xty[0] / max(1, self.xtx[0][0]),
                "pass_n": n, "pass_mean_ms": sy / max(1, n),
                "pass_ms_per_admitted_token": slope,
                "pass_intercept_ms": (sy - slope * sx) / max(1, n),
                "mean_admitted_tokens": sx / max(1, n),
                "pass_ms_no_admission": sy0 / max(1, n0), "passes_no_admission": n0,
                "calls": self.calls, "with_history": self.with_history,
                "written_tokens": self.written,
                "preempts": self.preempts, "preempt_tokens": self.preempt_tokens,
                "calls_running_below_28_qlen_ge_4": self.run_lo}

    def _unused(self):
        return {"calls": self.calls, "with_history": self.with_history,
                "written_tokens": self.written,
                "preempts": self.preempts, "preempt_tokens": self.preempt_tokens,
                "calls_running_below_28_qlen_ge_4": self.run_lo}
