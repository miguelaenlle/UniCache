"""Session-aware joint policy.

Queue: follow-up turns of sessions already seen go first (they are what the
score measures, and their prefix is likely cached), then the rest, shortest
prompt first with aging.

Cache: blocks are ranked once, when they turn idle, by idle time plus a bonus:
generated-token blocks are never reused and go first; prompt blocks of
sessions known to be multi-turn, or that were already reused, are kept longer.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.session_reqs = {}   # session -> set of request ids seen
        self.session_last = {}   # session -> first_seen of its latest request
        self.gaps = []
        self.multi_bonus = params.get("multi_bonus", 300000.0)
        self.hit_bonus = params.get("hit_bonus", 20000.0)
        self.short_bonus = params.get("short_bonus", 120000.0)
        self.cold_penalty = params.get("cold_penalty", 1e9)
        self.age_weight = params.get("age_weight", 0.0)
        self.short_prompt = params.get("short_prompt", 128)
        self.long_per_pass = params.get("long_per_pass", 1 << 30)
        self.long_running_cap = params.get("long_running_cap", 32)
        self.n_none = 0
        self.first_len = {}
        self.req_info = {}
        self.req_end = {}
        self.prev_waiting = set()
        self.req_meta = {}
        self.preempt_seen = set()
        self.n_preempted = 0
        self.running_hist = {}
        self.ev_age = []
        self.n_waiting_seen = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return now - 1e12
        k = now
        s = block.session
        warm = False
        if s is not None:
            if len(self.session_reqs.get(s, ())) > 1:
                k += self.multi_bonus
                warm = True
            elif self.first_len.get(s, 1 << 30) <= self.short_prompt:
                k += self.short_bonus
                warm = True
        if block.hits > 0:
            k += self.hit_bonus * min(block.hits, 5)
        elif not warm:
            k -= self.cold_penalty
        return k

    def on_idle(self, block, now):
        if block.request not in self.req_end:
            self.req_end[block.request] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.idle_since is not None and len(self.ev_age) < 20000:
            self.ev_age.append(now - block.idle_since)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        reqs = self.session_reqs
        keyed = []
        if waiting:
            rb = running // 4 * 4
            self.running_hist[rb] = self.running_hist.get(rb, 0) + 1
        for i, w in enumerate(waiting):
            s = w.session
            if s is None:
                follow = False
            else:
                seen = reqs.get(s)
                if seen is None:
                    seen = reqs[s] = set()
                    self.first_len[s] = w.prompt_tokens
                if w.request not in seen:
                    seen.add(w.request)
                    self.n_waiting_seen += 1
                    last = self.session_last.get(s)
                    if last is not None and len(self.gaps) < 5000:
                        self.gaps.append(w.first_seen - last)
                    self.session_last[s] = w.first_seen
                follow = len(seen) > 1
            if w.preempted:
                if w.request not in self.preempt_seen:
                    self.preempt_seen.add(w.request)
                    self.n_preempted += 1
                cls = 0
            elif follow:
                cls = 1
            elif w.prompt_tokens <= self.short_prompt:
                cls = 2
            else:
                cls = 3
            wait = now - w.first_seen
            keyed.append((cls, w.prompt_tokens - self.age_weight * wait, i))
        keyed.sort()
        cur = {w.request for w in waiting}
        info = self.req_info
        for r in self.prev_waiting - cur:
            info[r][2] = now
        for w in waiting:
            if w.request not in info:
                info[w.request] = [w.first_seen, w.session, None]
                self.req_meta[w.request] = [w.prompt_tokens, 0, 0, running]
        for pos, k in enumerate(keyed):
            m = self.req_meta[waiting[k[2]].request]
            m[1] += 1
            if pos > m[2]:
                m[2] = pos
        self.prev_waiting = cur
        out = []
        long_left = self.long_per_pass
        slots = self.long_running_cap - running
        for k in keyed:
            if k[0] < 3:
                slots -= 1
            elif slots <= 0:
                break
            else:
                slots -= 1
            if k[0] == 3:
                if long_left <= 0:
                    break
                long_left -= 1
            out.append(k[2])
        return out

    def stats(self):
        g = sorted(self.gaps)
        e = sorted(self.ev_age)
        m = sorted(self.first_len[s] for s, v in self.session_reqs.items() if len(v) > 1)
        o = sorted(self.first_len[s] for s, v in self.session_reqs.items() if len(v) == 1)

        def q(a):
            return [a[len(a) * k // 10] for k in (1, 3, 5, 7, 9)] if a else None
        acc = {}
        worst = []
        first_req = {}
        for r, (fs, s, adm) in self.req_info.items():
            if s not in first_req or fs < self.req_info[first_req[s]][0]:
                first_req[s] = r
        for r, (fs, s, adm) in self.req_info.items():
            end = self.req_end.get(r)
            if adm is None or end is None:
                continue
            multi = len(self.session_reqs.get(s, ())) > 1
            k = ("multi" if multi else "single") + ("_t1" if first_req[s] == r else "_tn")
            a = acc.setdefault(k, [0, 0.0, 0.0, []])
            a[0] += 1
            a[1] += adm - fs
            a[2] += end - adm
            a[3].append(round(adm - fs))
            if k == "multi_tn" and adm - fs > 8000:
                worst.append([round(adm - fs), round(fs)] + self.req_meta[r])
        return {
            "wait_service": {k: [a[0], round(a[1] / a[0]), round(a[2] / a[0]), q(sorted(a[3]))]
                             for k, a in acc.items()},
            "worst_tn": sorted(worst)[-30:],
            "preempted": self.n_preempted, "running_hist": self.running_hist,
            "ev_age": q(e), "first_len_multi": q(m), "first_len_single": q(o),
            "sessions": len(self.session_reqs),
            "multi_sessions": sum(1 for v in self.session_reqs.values() if len(v) > 1),
            "requests_seen": self.n_waiting_seen,
            "gap_p10_50_90": [g[len(g) // 10], g[len(g) // 2], g[9 * len(g) // 10]] if g else None,
        }
