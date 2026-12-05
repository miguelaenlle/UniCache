"""Joint policy: session-aware eviction plus first come first served admission.

Eviction order:
  1. generated-token blocks (never reused);
  2. stale prompt blocks: idle blocks of a session that its latest request
     did not use (oldest first);
  3. prompt blocks of the session expected to return last, deepest first.
Sessions with a request waiting in the queue are evicted only as a last resort."""
from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}    # idle generated-token blocks, oldest first
        self.stale = {}       # idle prompt blocks the session's latest request did not use
        self.sess_idle = {}   # session -> {block id: depth} of live idle prompt blocks
        self.where = {}       # idle prompt block id -> session
        self.last = {}        # session -> time its last request ended
        self.gap = {}         # session -> smoothed gap between turns, ms
        self.seen = set()
        self.waiting_sessions = set()
        self.n_protect_evict = 0
        self.n_stale_evict = 0
        self.default_gap = 12000.0
        self.k = 2.0
        self.req_out = {}     # running request -> output blocks so far
        self.req_sess = {}
        self.sess_out = {}    # session -> smoothed output blocks per request
        self.prefill_ratio = 500.0  # uncached prompt tokens worth one decode token
        self.age_per_ms = 1.0 / 60  # decode tokens of priority gained per ms waited

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            self.req_out[r] = self.req_out.get(r, 0) + 1
            self.req_sess[r] = block.session

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            r = block.request
            c = self.req_out.pop(r, None)
            if c is not None:
                s = self.req_sess.pop(r, None)
                old = self.sess_out.get(s)
                self.sess_out[s] = c if old is None else 0.5 * old + 0.5 * c
            return
        s = block.session
        d = self.sess_idle.get(s)
        if d is None:
            d = self.sess_idle[s] = {}
        elif self.last.get(s, -1.0) < now - 1.0:
            # a newer request of this session ended: blocks it did not use are stale
            for bid in d:
                self.stale[bid] = None
            d.clear()
        d[block.id] = block.depth
        self.where[block.id] = s
        self.last[s] = now

    def _drop(self, bid):
        self.out_idle.pop(bid, None)
        if self.stale.pop(bid, 1) is None:
            self.where.pop(bid, None)
            return
        s = self.where.pop(bid, 0)
        if s != 0:
            d = self.sess_idle.get(s)
            if d is not None:
                d.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def _next_use(self, s, now):
        t = self.last.get(s, now)
        elapsed = now - t
        g = self.gap.get(s, self.default_gap)
        return t + max(g, self.k * elapsed)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        for bid in self.stale:
            victims.append(bid)
            self.n_stale_evict += 1
            if len(victims) >= n:
                return victims
        protected = self.waiting_sessions
        ranked = []
        held = []
        for s, d in self.sess_idle.items():
            if not d:
                continue
            if s is not None and s in protected:
                held.append(s)
            else:
                ranked.append((self._next_use(s, now), s))
        ranked.sort(reverse=True)
        order = [s for _, s in ranked] + held
        for s in order:
            if s in protected:
                self.n_protect_evict += 1
            d = self.sess_idle[s]
            for bid in sorted(d, key=d.get, reverse=True):
                victims.append(bid)
                if len(victims) >= n:
                    return victims
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        ws = set()
        for w in waiting:
            s = w.session
            if s is None:
                continue
            ws.add(s)
            if w.request not in self.seen:
                self.seen.add(w.request)
                t = self.last.get(s)
                if t is not None:
                    g = max(0.0, now - t)
                    old = self.gap.get(s)
                    self.gap[s] = g if old is None else 0.5 * old + 0.5 * g
        self.waiting_sessions = ws
        if len(waiting) < 2:
            return [0] if waiting else []
        bs = self.block_size
        cost = []
        for i, w in enumerate(waiting):
            if w.preempted:
                cost.append((-1e18, i))
                continue
            d = self.sess_idle.get(w.session)
            k = 0
            if d:
                depths = set(d.values())
                while k in depths:
                    k += 1
            unc = max(0, w.prompt_tokens - k * bs)
            out = (self.sess_out.get(w.session, 1.0) + 0.5) * bs
            c = out + unc / self.prefill_ratio - self.age_per_ms * (now - w.first_seen)
            cost.append((c, i))
        cost.sort()
        return [i for _, i in cost]

    def stats(self):
        return {"protect_evict": self.n_protect_evict, "stale_evict": self.n_stale_evict}
