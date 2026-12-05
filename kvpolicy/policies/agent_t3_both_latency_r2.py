"""Joint policy: eviction ranks idle blocks by expected reuse value, admission
is first come first served."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.hit_bonus = params.get("hit_bonus", 30000.0)    # ms per past hit
        self.sess_bonus = params.get("sess_bonus", 30000.0)  # ms if session is multi-turn
        self.sess_reqs = {}    # session -> distinct requests that cached blocks
        self.last_req = {}     # session -> last request id seen
        self.t0 = None
        self.t1 = 0
        self.hits_idle = 0
        self.hit_with_hits = 0
        self.hit_multi = 0
        self.prior = params.get("prior", 13.5)       # output blocks, no history
        self.fu_prior = params.get("fu_prior", 17.0)  # follow-up mean output blocks
        self.shrink = params.get("shrink", 0.8)  # pseudo-turns of fu_prior in the session mean
        self.block_ms = params.get("block_ms", 320.0)  # ms to decode one block
        self.age = params.get("age", 0.0)
        self.plen = {}
        self.outb = {}
        self.req_sess = {}
        self.sess_list = {}
        self.run_hist = {}
        self.n_pre = 0
        self.wait_prompt = 0
        self.wait_n = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        b = self.hit_bonus * min(block.hits, 4)
        if self.sess_reqs.get(block.session, 0) >= 2:
            b += self.sess_bonus
        return now + b

    def on_cached(self, block, now):
        if self.t0 is None:
            self.t0 = now
        if block.is_output:
            self.outb[block.request] = self.outb.get(block.request, 0) + 1
        if block.request not in self.req_sess:
            self.req_sess[block.request] = block.session
            self.sess_list.setdefault(block.session, []).append(block.request)
        s = block.session
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.t1 = now
        if was_idle:
            self.hits_idle += 1
            if block.hits > 1:
                self.hit_with_hits += 1
            if self.sess_reqs.get(block.session, 0) >= 2:
                self.hit_multi += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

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
        if waiting:
            h = self.run_hist
            b = running // 4
            h[b] = h.get(b, 0) + 1
            for w in waiting:
                if w.preempted:
                    self.n_pre += 1
                    break
            self.wait_prompt += sum(w.prompt_tokens for w in waiting)
            self.wait_n += 1
        pl = self.plen
        for w in waiting:
            if w.request not in pl:
                pl[w.request] = (w.prompt_tokens, w.session in self.sess_list)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        sl, outb, prior = self.sess_list, self.outb, self.prior
        cost, age = self.block_ms, self.age
        fu_prior, shrink = self.fu_prior, self.shrink

        def k(i):
            w = waiting[i]
            reqs = sl.get(w.session)
            pred = prior
            if reqs:
                s, n = 0, 0
                for r in reqs:
                    if r != w.request:
                        s += outb.get(r, 0)
                        n += 1
                if n:
                    pred = (s + shrink * fu_prior) / (n + shrink)
            return pred * cost - age * (now - w.first_seen)
        return sorted(range(len(waiting)), key=k)

    def stats(self):
        by_turn = {}
        pairs = []
        sess_len_out = {}
        for s, reqs in self.sess_list.items():
            outs = [self.outb.get(r, 0) for r in reqs]
            for t, o in enumerate(outs):
                c = by_turn.setdefault(min(t, 6), [0, 0])
                c[0] += 1
                c[1] += o
            for a, b in zip(outs, outs[1:]):
                pairs.append((a, b))
            L = 1 if len(outs) == 1 else 2 if len(outs) <= 5 else 3
            c = sess_len_out.setdefault(L, [0, 0])
            c[0] += 1
            c[1] += outs[0]
        n = len(pairs)
        corr = 0.0
        if n > 2:
            ma = sum(a for a, _ in pairs) / n
            mb = sum(b for _, b in pairs) / n
            cov = sum((a - ma) * (b - mb) for a, b in pairs)
            va = sum((a - ma) ** 2 for a, _ in pairs)
            vb = sum((b - mb) ** 2 for _, b in pairs)
            corr = cov / (va * vb) ** 0.5 if va and vb else 0.0
        r2 = {}
        for width in (1, 16, 64, 256):
            groups = {}
            ys = []
            for r, (p, fu) in self.plen.items():
                if fu or r not in self.req_sess:
                    continue
                y = self.outb.get(r, 0)
                ys.append(y)
                groups.setdefault(p // width, []).append(y)
            if len(ys) < 3:
                continue
            m = sum(ys) / len(ys)
            sst = sum((y - m) ** 2 for y in ys)
            sse = 0.0
            multi = 0
            for g in groups.values():
                if len(g) < 2:
                    sse += sum((y - m) ** 2 for y in g)
                    continue
                multi += len(g)
                s = sum(g)
                for y in g:
                    sse += (y - (s - y) / (len(g) - 1)) ** 2
            r2[width] = [round(1 - sse / sst, 3), multi, len(ys)]
        return {
            "turn1_loo_r2_by_prompt_width": r2,
            "out_by_turn": {t: [c[0], round(c[1] / c[0], 1)] for t, c in sorted(by_turn.items())},
            "first_out_by_session_len": {t: [c[0], round(c[1] / c[0], 1)] for t, c in sorted(sess_len_out.items())},
            "consecutive_turn_corr": round(corr, 3),
            "pairs": n,
            "running_hist_when_waiting": dict(sorted(self.run_hist.items())),
            "passes_with_preempted": self.n_pre,
            "mean_waiting_prompt_tokens": self.wait_prompt / max(1, self.wait_n),
            "span_ms": self.t1 - (self.t0 or 0),
            "hits_idle": self.hits_idle,
            "hit_with_prior_hits": self.hit_with_hits,
            "hit_multi_session": self.hit_multi,
        }
