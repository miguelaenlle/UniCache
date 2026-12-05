"""Joint policy: output-first / LRU eviction, shortest-predicted-job-first admission.

Eviction: generated-token blocks are never reused, so they go first; prompt
blocks then leave in LRU order (tail before head, as they turned idle).

Admission: rank waiting requests by predicted service time (uncached prompt
prefill + predicted output length, taken from the session's previous turn),
minus an aging credit so nothing starves.
"""
import heapq

from kvpolicy.api import Policy as Base

PREFILL_MS_PER_TOKEN = 0.08
DECODE_MS_PER_TOKEN = 25.0
AGING = 0.03 # ms of predicted work forgiven per ms waited
EWMA = 0.6 # weight of the latest turn in a session's predicted output
NEW_PRIOR = 1.0  # new sessions: this share of the mean output
RETURNING_TURNS = 3# sessions with fewer finished requests are evicted first
RETURNING_BONUS_MS = 1e12 # how much younger their idle blocks are treated
LONG_PROMPT = 4096  # long prompts that have waited this long jump the queue
LONG_WAIT_MS = -1.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # idle output blocks, oldest first
        self.idle = {}         # idle prompt blocks of returning sessions, oldest first
        self.new_idle = {}     # idle prompt blocks of sessions seen only once
        self.sess_blocks = {}  # session -> cached prompt blocks it computed
        self.req_out = {}      # request -> output blocks so far
        self.req_sess = {}
        self.sess_out = {}     # session -> last observed output blocks
        self.sess_turns = {}
        self.seen = set()
        self.out_sum = 0
        self.out_n = 0
        self.first_sum = 0
        self.first_n = 0
        self.pairs = []        # (prev_out, out) for stats
        self.req_prompt = {}
        self.sess_end = {}
        self.gaps = []
        self.ev_age = ([], [])
        self.by_len = {}   # (first turn?, prompt bucket) -> [n, sum out]
        self.by_turn = {}  # turn bucket -> [n, sum out]

    # ---- cache ----
    def on_cached(self, block, now):
        r = block.request
        if r not in self.req_out:
            self.req_out[r] = 0
            self.req_sess[r] = block.session
        if block.is_output:
            self.req_out[r] += 1
        elif block.session is not None:
            s = block.session
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def _finish(self, r):
        n = self.req_out.pop(r, None)
        if n is None:
            return
        s = self.req_sess.pop(r, None)
        self.out_sum += n
        self.out_n += 1
        pt = self.req_prompt.pop(r, None)
        if pt is not None:
            k = (s is None or s not in self.sess_out, min(pt // 1024, 8))
            e = self.by_len.setdefault(k, [0, 0])
            e[0] += 1
            e[1] += n
        if s is not None:
            t = self.sess_turns.get(s, 0) + 1
            self.sess_turns[s] = t
            e = self.by_turn.setdefault(min(t, 30) // 3 * 3, [0, 0])
            e[0] += 1
            e[1] += n
            prev = self.sess_out.get(s)
            if prev is None:
                self.first_sum += n
                self.first_n += 1
                self.sess_out[s] = n
            else:
                if len(self.pairs) < 4000:
                    self.pairs.append((prev, n))
                self.sess_out[s] = EWMA * n + (1 - EWMA) * prev

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_end[block.session] = now
        if block.is_output:
            self.out_idle[block.id] = None
            self._finish(block.request)
        else:
            self._finish(block.request)
            if self.sess_turns.get(block.session, 0) >= RETURNING_TURNS:
                self.idle[block.id] = now + RETURNING_BONUS_MS
            else:
                self.new_idle[block.id] = now

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.new_idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if block.is_output:
            self.out_idle.pop(block.id, None)
            return
        if block.id in self.idle:
            self.ev_age[1].append(now - block.idle_since)
        elif block.id in self.new_idle:
            self.ev_age[0].append(now - block.idle_since)
        self.idle.pop(block.id, None)
        self.new_idle.pop(block.id, None)
        s = block.session
        if s is not None and s in self.sess_blocks:
            self.sess_blocks[s] -= 1

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        # merge the two LRU lists; returning sessions' blocks count as younger
        a = iter(self.new_idle.items())
        b = iter(self.idle.items())
        na = next(a, None)
        nb = next(b, None)
        while len(victims) < n and (na or nb):
            if nb is None or (na is not None and na[1] <= nb[1]):
                victims.append(na[0])
                na = next(a, None)
            else:
                victims.append(nb[0])
                nb = next(b, None)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.req_prompt:
                self.req_prompt[w.request] = w.prompt_tokens
                end = self.sess_end.get(w.session)
                if end is not None:
                    self.gaps.append(w.first_seen - end)
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        mean_out = NEW_PRIOR * self.out_sum / self.out_n if self.out_n else 5.0
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = 0
            out = mean_out
            if s is not None:
                cached = self.sess_blocks.get(s, 0) * bs
                out = self.sess_out.get(s, mean_out)
            uncached = max(0, w.prompt_tokens - min(cached, w.prompt_tokens))
            cost = uncached * PREFILL_MS_PER_TOKEN + out * bs * DECODE_MS_PER_TOKEN
            waited = now - w.first_seen
            if w.prompt_tokens >= LONG_PROMPT and waited > LONG_WAIT_MS:
                cost = -1e12 - waited
            keys.append((cost - AGING * waited, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        pairs = self.pairs
        def q(xs):
            xs = sorted(xs)
            return [len(xs)] + [round(xs[int(f * (len(xs) - 1))]) for f in (0.1, 0.5, 0.9, 0.99)] if xs else []
        st = {"gaps": q(self.gaps), "ev_age_new": q(self.ev_age[0]), "ev_age_ret": q(self.ev_age[1]),
              "by_len": {str(k): [v[0], round(v[1] / v[0], 1)] for k, v in sorted(self.by_len.items())},
              "by_turn": {str(k): [v[0], round(v[1] / v[0], 1)] for k, v in sorted(self.by_turn.items())},
              "first_mean": self.first_sum / max(1, self.first_n),"mean_out_blocks": self.out_sum / max(1, self.out_n), "finished": self.out_n}
        if pairs:
            import statistics
            a = [p for p, _ in pairs]
            b = [q for _, q in pairs]
            try:
                st["corr_prev_out"] = statistics.correlation(a, b)
            except Exception:
                pass
            st["out_hist"] = sorted(b)[:: max(1, len(b) // 20)]
        return st
