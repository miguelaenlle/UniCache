"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks that
the next turn of their session did not reuse ("dead"), then the remaining idle
blocks in least-recently-used order, sparing sessions that have a request waiting.

Admission: shortest uncached prompt first, with aging so no request waits long.
"""
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # idle output blocks, oldest first
        self.dead_idle = {}    # idle dead prompt blocks, oldest first
        self.live_idle = {}    # bid -> session, oldest first
        self.sess_idle = {}    # session -> {bid: None} idle live prompt blocks
        self.sess_live = {}    # session -> {bid: None} cached, not dead prompt blocks
        self.touched = {}      # bid -> clock of last use
        self.cur_req = {}      # session -> latest request that cached blocks
        self.last_end = {}     # session -> clock its blocks last turned idle
        self.waiting_sess = set()
        self.hit_age, self.ev_age, self.idle_n = {}, {}, {}
        self.prefill_cap = params.get("prefill_cap", 4096)  # uncached tokens admitted per pass
        self.cap_running = params.get("cap_running", True)
        self.pass_budget = params.get("pass_budget", 8192)
        self.pending = 0.0
        self.offered = {}
        self.out_cnt = {}# session -> output blocks cached by its current request
        self.out_est = {}      # session -> smoothed output blocks per request
        self.out_sum = 0.0
        self.out_n = 0
        self.err_sum = 0.0
        self.base_err = 0.0
        self.out_alpha = params.get("out_alpha", 0.5)
        self.out_w = params.get("out_w", 0.0)          # weight on predicted output tokens
        self.prefill_w = params.get("prefill_w", 1.0)  # weight on uncached prompt tokens
        self.aging = params.get("aging", 0.2)
        self.n = {"ev_out": 0, "ev_dead": 0, "ev_live": 0, "ev_protected": 0,
                  "dead": 0, "capped": 0}

    # ---- cache ----
    def on_cached(self, block, now):
        s, bid = block.session, block.id
        if s is None:
            return
        if block.is_output:
            if block.request == self.cur_req.get(s):
                self.out_cnt[s] = self.out_cnt.get(s, 0) + 1
            return
        self.touched[bid] = now
        self.sess_live.setdefault(s, {})[bid] = None
        if self.cur_req.get(s) != block.request:
            # a new turn: idle blocks of the session it did not reuse are dead
            if s in self.cur_req:
                self._learn_out(s, self.out_cnt.get(s, 0))
            self.out_cnt[s] = 0
            self.cur_req[s] = block.request
            thresh = self.last_end.get(s)
            idle = self.sess_idle.get(s)
            if thresh is not None and idle:
                touched, live = self.touched, self.sess_live[s]
                for b in [b for b in idle if touched.get(b, 0) <= thresh]:
                    del idle[b]
                    self.live_idle.pop(b, None)
                    live.pop(b, None)
                    self.dead_idle[b] = None
                    self.n["dead"] += 1

    @staticmethod
    def _bucket(ms):
        return int(math.log2(ms / 1000.0)) + 1 if ms >= 1000 else 0

    def _learn_out(self, s, c):
        """The session's previous request generated about c output blocks."""
        old = self.out_est.get(s)
        pred = old if old is not None else (self.out_sum / self.out_n if self.out_n else 4.0)
        self.err_sum += abs(pred - c)
        self.base_err += abs((self.out_sum / self.out_n if self.out_n else 4.0) - c)
        self.out_sum += c
        self.out_n += 1
        self.out_est[s] = c if old is None else (1 - self.out_alpha) * old + self.out_alpha * c

    def on_hit(self, block, now, was_idle):
        bid = block.id
        if was_idle and block.idle_since is not None:
            b = self._bucket(now - block.idle_since)
            self.hit_age[b] = self.hit_age.get(b, 0) + 1
        self.touched[bid] = now
        self.out_idle.pop(bid, None)
        self.dead_idle.pop(bid, None)
        s = self.live_idle.pop(bid, None)
        if s is not None:
            self.sess_idle.get(s, {}).pop(bid, None)
        if not block.is_output and block.session is not None:
            self.sess_live.setdefault(block.session, {})[bid] = None

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output:
            self.out_idle[bid] = None
            return
        s = block.session
        if s is None:
            self.live_idle[bid] = None
            return
        self.last_end[s] = now
        if bid in self.sess_live.get(s, ()):
            self.live_idle[bid] = s
            self.sess_idle.setdefault(s, {})[bid] = None
        else:
            self.dead_idle[bid] = None

    def on_evicted(self, block, now):
        bid = block.id
        self.out_idle.pop(bid, None)
        self.dead_idle.pop(bid, None)
        self.touched.pop(bid, None)
        s = self.live_idle.pop(bid, None)
        if s is not None:
            self.sess_idle.get(s, {}).pop(bid, None)
        if block.session is not None:
            self.sess_live.get(block.session, {}).pop(bid, None)

    def select_victims(self, n, now):
        victims = []
        for src, tag in ((self.out_idle, "ev_out"), (self.dead_idle, "ev_dead")):
            for bid in src:
                if len(victims) >= n:
                    break
                victims.append(bid)
                self.n[tag] += 1
        if len(victims) < n:
            ws = self.waiting_sess
            spared = []
            for bid, s in self.live_idle.items():
                if len(victims) >= n:
                    break
                if s in ws:
                    spared.append(bid)
                    continue
                victims.append(bid)
                self.n["ev_live"] += 1
                if not self.n["ev_live"] % 50:
                    t = self.touched.get(bid)
                    if t is not None:
                        b = self._bucket(now - t)
                        self.ev_age[b] = self.ev_age.get(b, 0) + 1
                        self.idle_n[len(self.live_idle) // 1000] = self.idle_n.get(len(self.live_idle) // 1000, 0) + 1
            for bid in spared:
                if len(victims) >= n:
                    break
                victims.append(bid)
                self.n["ev_protected"] += 1
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        # prompt tokens still to compute for requests admitted lately (estimate)
        offered = self.offered
        if offered:
            still = {w.request for w in waiting}
            self.pending += sum(u for r, u in offered.items() if r not in still)
        self.pending = max(0.0, self.pending - self.pass_budget)
        self.offered = {}
        if len(waiting) <= 1:
            if waiting and self.cap_running:
                w = waiting[0]
                cached = len(self.sess_live.get(w.session, ())) * self.block_size
                self.offered = {w.request: max(w.prompt_tokens - cached, 0)}
            return list(range(len(waiting)))
        bs = self.block_size
        live = self.sess_live
        aging = self.aging
        keys = []
        for i, w in enumerate(waiting):
            cached = len(live.get(w.session, ())) * bs if w.session is not None else 0
            work = self.prefill_w * max(w.prompt_tokens - cached, 0)
            if self.out_w:
                est = self.out_est.get(w.session)
                if est is None:
                    est = self.out_sum / self.out_n if self.out_n else 4.0
                work += self.out_w * est * bs
            keys.append((work - aging * (now - w.first_seen), i, max(w.prompt_tokens - cached, 0)))
        keys.sort()
        cap = self.prefill_cap
        if not cap:
            return [i for _, i, _ in keys]
        out, total = [], 0
        if self.cap_running:
            total = self.pending
            if total >= cap:
                self.n["capped"] += 1
                return [keys[0][1]] if total < 2 * cap else []
        for _, i, u in keys:
            if out and total + u > cap:
                break
            out.append(i)
            total += u
            self.offered[waiting[i].request] = u
        if len(out) < len(keys):
            self.n["capped"] += 1
        return out

    def stats(self):
        d = dict(self.n)
        d["hit_age"] = dict(sorted(self.hit_age.items()))
        d["ev_age"] = dict(sorted(self.ev_age.items()))
        d["idle_k"] = dict(sorted(self.idle_n.items()))
        if self.out_n:
            d["out_blocks_mean"] = round(self.out_sum / self.out_n, 2)
            d["out_mae_session"] = round(self.err_sum / self.out_n, 2)
            d["out_mae_global"] = round(self.base_err / self.out_n, 2)
        return d
