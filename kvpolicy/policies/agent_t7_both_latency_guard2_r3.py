"""Joint policy.

Eviction: generated-token blocks first (never reused), then least recently used
prompt blocks, sparing sessions that have a request waiting to be admitted.
Admission: shortest predicted job first (uncached prefill plus the output length
predicted from the session's earlier turns), with aging so that no request
waits much longer than under first come first served.
"""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_MS = 4000.0      # requests waiting longer than this go first, oldest first
TOK_PER_MS = 0.5     # aging rate: one ms of waiting offsets this many tokens
OUT_EMA = 0.5
PREFILL_TOK_PER_OUT = 512.0   # uncached prompt tokens worth one generated token
OUT_W = 0.0                 # weight of predicted output in the admission key
GAP_EMA = 0.3
SESSION_EVICT = True
GAP_W = 0.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}      # prompt blocks, oldest idle first
        self.out = {}       # output blocks
        self.sess = {}      # block id -> session
        self.cached = defaultdict(int)  # session -> cached prompt blocks
        self.waiting_sessions = set()
        self.outn = defaultdict(int)    # request -> output blocks so far
        self.sreq = {}                  # session -> latest request
        self.pred = {}                  # session -> EMA of output blocks per turn
        self.perr = [0.0, 0.0, 0]       # abs err of EMA, abs err of global mean, n
        self.osum = 0.0
        self.on = 0
        self.seen_req = {}
        self.sdepth = defaultdict(dict)  # session -> idle prompt block -> depth
        self.dead = {}                   # idle blocks on an abandoned branch
        self.n_dead = 0
        self.n_dead_hit = 0
        self.blk = {}                    # idle prompt block id -> Block
        self.turns = {}                  # session -> requests seen
        self.last_idle = {}            # session -> last time a block turned idle
        self.gap = {}                    # session -> EMA of gap between turns
        self.gsum = 0.0
        self.gn = 0
        self.n_orders = 0
        self.n_reordered = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.outn[block.request] += 1
        s = block.session
        if s is not None and self.sreq.get(s) != block.request:
            prev = self.sreq.get(s)
            self.sreq[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1
            t = self.last_idle.get(s)
            if t is not None:
                g = now - t
                self.gsum += g
                self.gn += 1
                og = self.gap.get(s)
                self.gap[s] = g if og is None else og + GAP_EMA * (g - og)
            if prev is not None:
                o = self.outn.pop(prev, 0)
                gm = self.osum / self.on if self.on else o
                p = self.pred.get(s)
                if p is not None:
                    self.perr[0] += abs(p - o)
                    self.perr[1] += abs(gm - o)
                    self.perr[2] += 1
                self.pred[s] = o if p is None else p + OUT_EMA * (o - p)
                self.osum += o
                self.on += 1
        if not block.is_output and s is not None:
            self.sess[block.id] = s
            self.cached[s] += 1
            r = block.request
            if r not in self.seen_req:
                # first block this request computed: its prefix match ended
                # here, so the session's older idle blocks at this depth or
                # deeper belong to an abandoned branch
                self.seen_req[r] = None
                if len(self.seen_req) > 4096:
                    del self.seen_req[next(iter(self.seen_req))]
                d = block.depth
                sd = self.sdepth.get(s)
                if sd:
                    for bid, dep in list(sd.items()):
                        if dep >= d and bid in self.idle:
                            del self.idle[bid]
                            del sd[bid]
                            self.dead[bid] = None
                            self.n_dead += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        else:
            self.idle[block.id] = None
            if block.session is not None:
                self.sdepth[block.session][block.id] = block.depth
                self.blk[block.id] = block
                if block.request == self.sreq.get(block.session):
                    self.last_idle[block.session] = now

    def _forget(self, block):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)
        if self.dead.pop(block.id, 0) is None:
            return True
        self.blk.pop(block.id, None)
        sd = self.sdepth.get(block.session)
        if sd is not None:
            sd.pop(block.id, None)
            if not sd:
                del self.sdepth[block.session]
        return False

    def on_hit(self, block, now, was_idle):
        if self._forget(block):
            self.n_dead_hit += 1

    def on_evicted(self, block, now):
        self._forget(block)
        s = self.sess.pop(block.id, None)
        if s is not None:
            c = self.cached[s] - 1
            if c > 0:
                self.cached[s] = c
            else:
                del self.cached[s]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        for bid in self.dead:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        need = n - len(victims)
        if need <= 0:
            return victims
        ws, sess = self.waiting_sessions, self.sess
        if SESSION_EVICT:
            idle = self.idle
            for bid in idle:            # blocks without a session first
                if bid not in sess:
                    victims.append(bid)
                    if len(victims) >= n:
                        return victims
            gdef = self.gsum / self.gn if self.gn else 30000.0
            gap, last = self.gap, self.last_idle
            ranked = []
            for s, sd in self.sdepth.items():
                if sd:
                    age = now - last.get(s, 0.0)
                    g = gap.get(s, gdef)
                    ranked.append((s in ws, -age / (GAP_W * g + gdef), s))
            ranked.sort(key=lambda x: (x[0], x[1]))
            blk, turns, shared = self.blk, self.turns, set()
            for _, _, s in ranked:
                t = turns.get(s, 0) + 1
                for bid in self.sdepth[s]:
                    b = blk.get(bid)
                    if b is not None and b.hits > t:
                        shared.add(bid)  # reused by other sessions too
                        continue
                    victims.append(bid)
                    if len(victims) >= n:
                        return victims
            for bid in idle:             # shared blocks last, least recently used first
                if bid in shared:
                    victims.append(bid)
                    if len(victims) >= n:
                        return victims
            return victims
        spared = []
        for bid in self.idle:
            if sess.get(bid) in ws:
                spared.append(bid)
                continue
            victims.append(bid)
            need -= 1
            if need == 0:
                return victims
        victims.extend(spared[:need])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_orders += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs, cached, pred = self.block_size, self.cached, self.pred
        gm = self.osum / self.on if self.on else 0.0
        old, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if w.preempted or age >= AGE_MS:
                old.append((w.first_seen, i))
            else:
                hit = cached.get(w.session, 0) * bs if w.session is not None else 0
                cost = max(w.prompt_tokens - w.computed_tokens - hit, 0)
                po = pred.get(w.session, gm) * bs
                rest.append((cost + OUT_W * po * PREFILL_TOK_PER_OUT - age * TOK_PER_MS, i))
        old.sort()
        rest.sort()
        res = [i for _, i in old] + [i for _, i in rest]
        if res != list(range(len(waiting))):
            self.n_reordered += 1
        return res

    def stats(self):
        e = self.perr
        return {"orders": self.n_orders, "reordered": self.n_reordered,
                "dead_marked": self.n_dead, "dead_hit": self.n_dead_hit,
                "mean_out_blocks": round(self.osum / max(self.on, 1), 2),
                "ema_abs_err": round(e[0] / max(e[2], 1), 2),
                "globalmean_abs_err": round(e[1] / max(e[2], 1), 2)}
