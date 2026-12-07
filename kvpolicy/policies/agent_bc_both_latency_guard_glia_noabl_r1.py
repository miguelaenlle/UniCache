"""Joint policy: eviction drops generated-token blocks first (never reused),
then prompt blocks least recently used, where blocks of sessions with several
requests count as younger; admission by arrival time plus a capped penalty per
estimated uncached prompt token."""
from itertools import islice

from kvpolicy.api import Policy as Base


def _cls(p):
    if p < 512:
        return "lt512"
    if p < 2048:
        return "512-2k"
    if p < 4096:
        return "2k-4k"
    return "ge4k"


def _q(v):
    v = sorted(v)
    n = len(v)
    if not n:
        return {"n": 0}
    return {"n": n, "mean": round(sum(v) / n),
            "p90": round(v[min(n - 1, n * 90 // 100)]),
            "p99": round(v[min(n - 1, n * 99 // 100)]),
            "max": round(v[-1])}


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # output blocks, insertion-ordered
        self.idle = {}      # prompt blocks, insertion-ordered: oldest idle first
        self.idle_multi = {}  # protected prompt blocks: multi-request session or hit before
        self.bonus = 60000.0  # ms of extra idle life for those blocks
        self.multi_min = 2
        self.share_cap = 1.0 # protected share of idle cache above which the bonus is off
        self.last_req = {}  # session -> last request seen caching a block
        self.nreq = {}      # session -> requests seen
        self.resident = {}  # session -> resident prompt blocks
        self.alpha = 4.0  # ms of queue priority per uncached prompt token
        self.cap = 34900.0 # most priority a request can lose, ms
        self.use_res = True
        self.out_first = True
        self.fcfs = False   # return the queue as given (baseline measurement)
        self.beta = 30.0    # ms of priority per expected output token above the mean
        self.out_lim = 20000.0  # most the output term can move a request, ms
        self.out_blocks = {}  # request -> output blocks cached
        self.prev_out = {}  # session -> output blocks of its previous request
        self.out_mean = 20.0  # running mean of finished requests' output blocks
        self.est_used = {}  # request -> previous-request estimate (measurement)
        self.pairs = []     # (estimate, actual) output blocks
        self.p_full = 0
        self.p_free = 0
        self.readm = {}
        # measurement
        self.hits_out = 0
        self.fs = {}        # request -> (first_seen, class, capped)
        self.waiting_prev = set()
        self.admit = {}     # request -> first admission time
        self.readmits = 0
        self.last_pc = {}   # request -> time its last computed prompt block was cached
        self.last_now = 0.0
        self.calls_multi = 0
        self.calls_diff = 0
        self.res_entries = 0
        self.res_changed = 0
        self.res_tokens = 0
        self.overtakes = {}
        self.b_in = [0, 0]      # blocks turned idle: [single, protected]
        self.b_hit = [0, 0]     # hit while idle
        self.b_ev = [0, 0]      # evicted
        self.h = [0, 0, 0]      # protected only by hits>0: idle, hit, evicted
        self.ev_calls = 0
        self.share_sum = 0.0
        self.share_max = 0.0
        self.share_off = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            if self.last_req.get(s) != block.request:
                old = self.last_req.get(s)
                if old is not None:
                    ob = self.out_blocks.get(old, 0)
                    self.prev_out[s] = ob
                    self.out_mean += (ob - self.out_mean) * 0.01
                    e = self.est_used.get(old)
                    if e is not None:
                        self.pairs.append((e, ob))
                    self.est_used[block.request] = ob
                self.last_req[s] = block.request
                self.nreq[s] = self.nreq.get(s, 0) + 1
            if not block.is_output:
                self.resident[s] = self.resident.get(s, 0) + 1
        if not block.is_output:
            self.last_pc[block.request] = now
        else:
            self.out_blocks[block.request] = self.out_blocks.get(block.request, 0) + 1

    def on_idle(self, block, now):
        if block.is_output and self.out_first:
            self.idle_out[block.id] = None
            return
        multi = self.nreq.get(block.session, 0) >= self.multi_min
        if not block.is_output and (multi or block.hits > 0):
            self.idle_multi[block.id] = (now, not multi)
            self.b_in[1] += 1
            if not multi:
                self.h[0] += 1
        else:
            self.idle[block.id] = (now, False)
            if not block.is_output:
                self.b_in[0] += 1

    def on_hit(self, block, now, was_idle):
        if block.is_output:
            self.hits_out += 1
        self.idle_out.pop(block.id, None)
        if self.idle.pop(block.id, None) is not None:
            self.b_hit[0] += 1
        v = self.idle_multi.pop(block.id, None)
        if v is not None:
            self.b_hit[1] += 1
            if v[1]:
                self.h[1] += 1

    def on_evicted(self, block, now):
        s = block.session
        if not block.is_output and s is not None:
            c = self.resident.get(s, 0) - 1
            if c > 0:
                self.resident[s] = c
            else:
                self.resident.pop(s, None)
        self.idle_out.pop(block.id, None)
        if self.idle.pop(block.id, None) is not None and not block.is_output:
            self.b_ev[0] += 1
        v = self.idle_multi.pop(block.id, None)
        if v is not None:
            self.b_ev[1] += 1
            if v[1]:
                self.h[2] += 1

    def select_victims(self, n, now):
        self.ev_calls += 1
        bonus = self.bonus
        tot = len(self.idle_out) + len(self.idle) + len(self.idle_multi)
        if tot:
            sh = len(self.idle_multi) / tot
            self.share_sum += sh
            if sh > self.share_max:
                self.share_max = sh
            if sh > self.share_cap:
                bonus = 0.0
                self.share_off += 1
        victims = list(islice(self.idle_out, n))
        if len(victims) >= n:
            return victims
        # merge two LRU lists; protected blocks count as younger by bonus
        single = iter(self.idle.items())
        multi = iter(self.idle_multi.items())
        a = next(single, None)
        b = next(multi, None)
        while len(victims) < n and (a is not None or b is not None):
            if b is None or (a is not None and a[1][0] <= b[1][0] + bonus):
                victims.append(a[0])
                a = next(single, None)
            else:
                victims.append(b[0])
                b = next(multi, None)
        return victims

    # ---- queue ----
    def _record(self, waiting, cur):
        """Requests shown last pass and gone now were admitted at last_now."""
        gone = self.waiting_prev - cur
        for r in gone:
            if r in self.admit:
                self.readmits += 1
                _, c, cp = self.fs[r]
                k = c + ("/capped" if cp else "")
                self.readm[k] = self.readm.get(k, 0) + 1
                continue
            self.admit[r] = self.last_now
            fs, c, _ = self.fs[r]
            for w in waiting:  # still-waiting earlier arrivals it overtook
                if w.first_seen < fs:
                    k = c + ">" + _cls(w.prompt_tokens)
                    self.overtakes[k] = self.overtakes.get(k, 0) + 1

    def order(self, waiting, running, now):
        cur = {w.request for w in waiting}
        self._record(waiting, cur)
        self.waiting_prev = cur
        self.last_now = now
        res = self.resident
        a = self.alpha
        cap = self.cap
        fsd = self.fs
        if waiting:
            if running >= 32:
                self.p_full += 1
            else:
                self.p_free += 1
        po = self.prev_out
        om = self.out_mean
        b16 = self.beta * 16
        lim = self.out_lim
        keys = []
        for i, w in enumerate(waiting):
            p = w.prompt_tokens
            cached = res.get(w.session, 0) * 16 if w.session is not None else 0
            if cached:
                self.res_entries += 1
                if a * p < cap or a * max(0, p - cached) < cap:
                    self.res_changed += 1
                    self.res_tokens += min(cached, p)
            if not self.use_res:
                cached = 0
            unc = p - min(cached, p)
            pen = a * unc
            capped = pen >= cap
            prev = fsd.get(w.request)
            if prev is None:
                fsd[w.request] = (w.first_seen, _cls(p), capped)
            elif capped and not prev[2]:
                fsd[w.request] = (prev[0], prev[1], True)
            ob = po.get(w.session) if w.session is not None else None
            d = 0.0
            if ob is not None and b16:
                d = max(-lim, min(lim, b16 * (ob - om)))
            keys.append((w.first_seen + min(pen, cap) + d, i))
        keys.sort()
        out = list(range(len(waiting))) if self.fcfs else [i for _, i in keys]
        if len(waiting) > 1:
            self.calls_multi += 1
            if out != list(range(len(waiting))):
                self.calls_diff += 1
        return out

    def stats(self):
        waits, ttft = {}, {}
        allt = []
        over = {"capped>53.7s": 0, "capped>58.2s": 0, "other>53.7s": 0, "other>58.2s": 0}
        for r, t in self.admit.items():
            fs, c, capped = self.fs[r]
            w = t - fs
            e = max(t, self.last_pc.get(r, t)) - fs  # est. TTFT: last prompt block cached
            for k in (c, "capped") if capped else (c,):
                waits.setdefault(k, []).append(w)
                ttft.setdefault(k, []).append(e)
            allt.append((e, c, capped))
            g = "capped" if capped else "other"
            if e > 53700:
                over[g + ">53.7s"] += 1
            if e > 58200:
                over[g + ">58.2s"] += 1
        allt.sort()
        top = allt[len(allt) * 99 // 100:]
        topc = {}
        for _, c, capped in top:
            topc[c] = topc.get(c, 0) + 1
            if capped:
                topc["capped"] = topc.get("capped", 0) + 1
        out = {"hits_out": self.hits_out, "calls_multi": self.calls_multi,
               "calls_diff": self.calls_diff, "res_entries": self.res_entries,
               "res_changed": self.res_changed,
               "res_tokens_mean": round(self.res_tokens / max(1, self.res_changed)),
               "admitted": len(self.admit), "readmits": self.readmits,
               "ttft_est_all": _q([e for e, _, _ in allt]),
               "ttft_est_over": over,
               "top1pct_ttft_est_by_class": topc,
               "blocks_idle_single_bonus": self.b_in,
               "blocks_hit_single_bonus": self.b_hit,
               "blocks_evicted_single_bonus": self.b_ev,
               "hitsrule_idle_hit_evicted": self.h,
               "bonus_share_of_idle_mean": round(self.share_sum / max(1, self.ev_calls), 3),
               "bonus_share_of_idle_max": round(self.share_max, 3),
               "share_cap_calls": self.share_off,
               "overtakes": self.overtakes,
               "passes_waiting_full32_vs_free": [self.p_full, self.p_free],
               "readmits_by_class": self.readm,
               "out_mean_blocks": round(self.out_mean, 1)}
        pr = self.pairs
        if len(pr) > 2:
            n = len(pr)
            mx = sum(a for a, _ in pr) / n
            my = sum(b for _, b in pr) / n
            sxy = sum((a - mx) * (b - my) for a, b in pr)
            sxx = sum((a - mx) ** 2 for a, _ in pr)
            syy = sum((b - my) ** 2 for _, b in pr)
            out["out_pairs"] = {"n": n, "mean_est": round(mx, 1), "mean_act": round(my, 1),
                                "corr": round(sxy / max(1e-9, (sxx * syy) ** 0.5), 3)}
            out["out_act_dist"] = _q([b for _, b in pr])
        for c in waits:
            out["wait_" + c] = _q(waits[c])
            out["ttft_" + c] = _q(ttft[c])
        return out
