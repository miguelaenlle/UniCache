"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks of
the session most overdue relative to its own turn gap: score is
(now - session last idle) / (its smoothed gap + GAP0). Within a session,
blocks leave in the order they turned idle (tail before head).
Admission: shortest estimated uncached prompt first, with aging."""
from kvpolicy.api import Policy as Base

AGE_MS = 10000.0   # every AGE_MS of waiting counts as AGE_TOK tokens of work saved
AGE_TOK = 4000.0
GAP0 = 2000.0     # ms added to every session's gap estimate
OUT_W = 0.0
PT_W = 0.0
RESERVE = 500   # blocks kept free for running requests to grow into        # weight of the prompt's footprint in cache (admission is cache-bound)     # prompt tokens of work one generated token is worth
NEW_GAP_W = 1.0 # gap of a session with one turn so far, as a share of the mean gap


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}         # idle output blocks, oldest first
        self.sidle = {}       # session -> {id: None} idle prompt blocks, oldest first
        self.where = {}       # id -> session key of its idle entry
        self.last_idle = {}   # session -> last time one of its blocks turned idle
        self.gap = {}         # session -> smoothed gap from turn end to next turn, ms
        self.gsum = 0.0
        self.ngaps = 0
        self.sess_depth = {}  # session -> {depth: count} of cached prompt blocks
        self.sess_reqs = {}   # session -> set of requests seen
        self.blk = {}         # id -> (session, depth) for prompt blocks
        self.calls = 0
        self.npre = 0
        self.nheld = 0
        self.ncached = 0      # blocks in cache (cached minus evicted)
        self.qhist = {}
        self.rhist = {}
        self.cur_out = {}     # session -> request whose output blocks are being counted
        self.cur_n = {}       # session -> output blocks of that request so far
        self.outlen = {}      # session -> smoothed output blocks per request
        self.osum = 0.0
        self.on = 0

    # ---- cache ----
    def on_cached(self, block, now):
        self.ncached += 1
        s = block.session
        if block.is_output:
            # count generated blocks per request; fold into the session's estimate
            # when the request's first output block appears for a new request
            if block.request != self.cur_out.get(s):
                self._fold(s)
                self.cur_out[s] = block.request
                self.cur_n[s] = 0
            self.cur_n[s] += 1
            return
        r = self.sess_reqs.get(s)
        if r is None:
            r = self.sess_reqs[s] = set()
        if block.request not in r:
            r.add(block.request)
            last = self.last_idle.get(s)
            if last is not None:
                gap = max(now - last, 0.0)
                self.ngaps += 1
                self.gsum += gap
                g = self.gap.get(s)
                self.gap[s] = gap if g is None else 0.5 * g + 0.5 * gap
        self.blk[block.id] = (s, block.depth)
        d = self.sess_depth.setdefault(s, {})
        d[block.depth] = d.get(block.depth, 0) + 1

    def _fold(self, s):
        n = self.cur_n.get(s)
        if n is None:
            return
        o = self.outlen.get(s)
        self.outlen[s] = n if o is None else 0.5 * o + 0.5 * n
        self.osum += n
        self.on += 1

    def out_est(self, s):
        o = self.outlen.get(s)
        c = self.cur_n.get(s)
        if o is None:
            o = c
        if o is None:
            o = self.osum / self.on if self.on else 0.0
        return o * self.block_size

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        s = block.session
        self.last_idle[s] = now
        q = self.sidle.get(s)
        if q is None:
            q = self.sidle[s] = {}
        q[block.id] = None
        self.where[block.id] = s

    def _drop(self, bid):
        self.out.pop(bid, None)
        s = self.where.pop(bid, None)
        if s is not None:
            q = self.sidle.get(s)
            if q is not None:
                q.pop(bid, None)
                if not q:
                    del self.sidle[s]

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self.ncached -= 1
        self._drop(block.id)
        sd = self.blk.pop(block.id, None)
        if sd is not None:
            d = self.sess_depth.get(sd[0])
            if d is not None:
                c = d.get(sd[1], 0) - 1
                if c <= 0:
                    d.pop(sd[1], None)
                else:
                    d[sd[1]] = c
                if not d:
                    del self.sess_depth[sd[0]]

    def select_victims(self, n, now):
        v = []
        for bid in self.out:
            if len(v) >= n:
                return v
            v.append(bid)
        g0 = NEW_GAP_W * (self.gsum / self.ngaps if self.ngaps else 0.0)
        ranked = []
        for s, q in self.sidle.items():
            g = self.gap.get(s, g0)
            ranked.append(((now - self.last_idle.get(s, 0.0)) / (g + GAP0), s))
        ranked.sort(reverse=True)
        for _, s in ranked:
            for bid in self.sidle[s]:
                if len(v) >= n:
                    return v
                v.append(bid)
        return v

    def cached_tokens(self, session):
        d = self.sess_depth.get(session)
        if not d:
            return 0
        k = 0
        while k in d:
            k += 1
        return k * self.block_size

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        self.qhist[min(len(waiting), 10)] = self.qhist.get(min(len(waiting), 10), 0) + 1
        self.rhist[running // 8] = self.rhist.get(running // 8, 0) + 1
        if len(waiting) <= 1 and RESERVE <= 0:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                self.npre += 1
                keys.append((-1e18, i))
                continue
            c = self.cached_tokens(w.session)
            work = max(w.prompt_tokens - max(c, w.computed_tokens), 0)
            age = now - w.first_seen
            keys.append((work + PT_W * w.prompt_tokens + OUT_W * self.out_est(w.session)
                         - age * AGE_TOK / AGE_MS, i))
        keys.sort()
        if RESERVE <= 0:
            return [i for _, i in keys]
        # hold back requests that would leave too little room for running
        # requests to grow (a full cache preempts them)
        nidle = len(self.out) + len(self.where)
        room = self.capacity_blocks - RESERVE - (self.ncached - nidle)
        res = []
        for _, i in keys:
            w = waiting[i]
            need = (w.prompt_tokens - self.cached_tokens(w.session)) // self.block_size + 1
            if need > room and not w.preempted:
                self.nheld += 1
                break
            room -= need
            res.append(i)
        return res

    def stats(self):
        return {"calls": self.calls, "preempted_seen": self.npre, "held": self.nheld,
                "qhist": str(sorted(self.qhist.items())), "rhist": str(sorted(self.rhist.items())),"sessions_seen": len(self.sess_reqs),
                "ngaps": self.ngaps, "mean_out_tokens": self.osum * self.block_size / self.on if self.on else 0,
                "outs": sorted(int(v) for v in self.outlen.values())[::40],
                "mean_gap": self.gsum / self.ngaps if self.ngaps else 0,
                "gaps": sorted(int(v) for v in self.gap.values())[::10]}
