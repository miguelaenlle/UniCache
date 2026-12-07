"""Joint policy: output blocks evicted first, then least recently used.

Admission: decode dominates service time here, and output length depends
strongly on prompt length (short prompts generate far more). The policy learns
the mean output length per prompt-length bucket online and admits by predicted
service time minus time already waited (shortest expected job first, aged).
Requests past AGE_MS of waiting go first, first come first served."""
from kvpolicy.api import Policy as Base

W = 20.0          # weight of predicted service time against time waited
ITL_MS = 21.0       # ms per generated token
AGE_MS = 900_000.0  # past this wait: first come first served, ahead of the rest
DUE_SLACK = 1.5     # due after this many admissions per request ahead at arrival
DUE_EXTRA = 60    # plus this many
HOLD = True         # hold back requests that would eat into RESERVE
RESERVE = 1000
GROW = 0.3        # share of predicted output blocks counted as a request's need      # free blocks kept for running requests to grow into
SPARE = True     # spare cached blocks of sessions with a request waiting
SESS_W = 0.5      # weight of the session's previous output length, if known
BUCKETS = (128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144, 8192,
           16384, 1 << 30)
PRIOR = (672.0, 672.0, 445.0, 445.0, 339.0, 339.0, 117.0, 117.0, 124.0, 124.0,
         107.0, 107.0, 103.0, 110.0)  # mean output blocks
PRIOR_N = 10.0


def bucket(tokens):
    for i, b in enumerate(BUCKETS):
        if tokens < b:
            return i
    return len(BUCKETS) - 1


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}    # idle output blocks, oldest first
        self.idle = {}   # idle prompt blocks, oldest first
        self.held = 0    # cached blocks held by running requests
        self.live = 0    # cached blocks
        self.holds = 0
        self.req = {}    # request -> (prompt bucket, session)
        self.lo = {}     # request -> lowest output depth seen
        self.done = set()
        self.sum = [p * PRIOR_N for p in PRIOR]
        self.cnt = [PRIOR_N] * len(PRIOR)
        self.sess_out = {}  # session -> output blocks of its last finished request
        self.blk_ms = block_size * ITL_MS * W
        self.preempt = set()
        self.n_calls = self.run_sum = self.n_under = self.backfills = 0
        self.wait_sess = set()
        self.spare_used = 0
        self.prev = set()   # requests waiting at the previous pass
        self.adm = 0        # requests admitted so far
        self.due = {}       # request -> admission count at which it is due

    # ---- cache ----
    def on_cached(self, block, now):
        self.held += 1
        self.live += 1
        if block.is_output:
            r = block.request
            if block.depth < self.lo.get(r, 1 << 30):
                self.lo[r] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            r = block.request
            if r not in self.done and r in self.lo:
                # tail turns idle first: this is the request's last output block
                self.done.add(r)
                o = block.depth - self.lo.pop(r) + 1
                info = self.req.pop(r, None)
                if info is not None:
                    b, s = info
                    self.sum[b] += o
                    self.cnt[b] += 1
                    if s is not None:
                        self.sess_out[s] = o
        else:
            self.idle[block.id] = block.session
        self.held -= 1

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.held += 1
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.live -= 1
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        # prompt blocks, oldest first, sparing sessions with a request waiting
        ws, spared = self.wait_sess, []
        for bid, s in self.idle.items():
            if len(victims) >= n:
                return victims
            if s is not None and s in ws:
                spared.append(bid)
            else:
                victims.append(bid)
        need = n - len(victims)
        if need > 0:
            self.spare_used += min(need, len(spared))
            victims.extend(spared[:need])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        old, young, preds = [], [], {}
        req, sess_out, sm, cn = self.req, self.sess_out, self.sum, self.cnt
        if SPARE:
            self.wait_sess = {w.session for w in waiting}
        # count admissions (requests that left the queue). A request is due
        # once about as many have been admitted as were ahead of it when it
        # arrived, i.e. when first come first served would have admitted it.
        due = self.due
        cur = {w.request for w in waiting}
        for r in self.prev - cur:
            self.adm += 1
            due.pop(r, None)
        self.prev = cur
        adm = self.adm
        if waiting:
            self.n_calls += 1
            self.run_sum += running
            if running < 32:
                self.n_under += 1
        for i, w in enumerate(waiting):
            wait = now - w.first_seen
            if w.preempted:
                self.preempt.add(w.request)
            d = due.get(w.request)
            if d is None:
                d = due[w.request] = adm + DUE_SLACK * i + DUE_EXTRA
            if w.preempted or wait > AGE_MS or adm >= d:
                old.append(i)
                continue
            b = bucket(w.prompt_tokens)
            if w.request not in req:
                req[w.request] = (b, w.session)
            pred = sm[b] / cn[b]
            so = sess_out.get(w.session)
            if so is not None:
                pred = (1 - SESS_W) * pred + SESS_W * so
            young.append((pred * self.blk_ms - wait, i))
            preds[i] = pred
        young.sort()
        if not young:
            return old
        # backfill: requests that fit in the free blocks go ahead of the first
        # that does not, since the engine stops at the first misfit. Requests
        # that are due go first regardless and are never held back.
        held = self.live - len(self.out) - len(self.idle)
        free = self.capacity_blocks - held - RESERVE
        bs = self.block_size
        for i in old:
            w = waiting[i]
            free -= (w.prompt_tokens - w.computed_tokens) // bs + 1
        fit, rest = list(old), []
        for k, i in young:
            w = waiting[i]
            need = (w.prompt_tokens - w.computed_tokens) // bs + 1 + preds[i] * GROW
            if need <= free and len(fit) + running < 32:
                fit.append(i)
                free -= need
            else:
                rest.append(i)
        if rest and fit and rest[0] < fit[-1]:
            self.backfills += 1
        if HOLD and rest:
            # keep a reserve for running requests to grow into, rather than
            # admit and have the engine preempt one of them later
            self.holds += 1
            return fit
        return fit + rest

    def stats(self):
        return {"preempted": len(self.preempt), "busy_calls": self.n_calls,
                "mean_running": round(self.run_sum / max(1, self.n_calls), 2),
                "under32": self.n_under, "backfills": self.backfills,
                "held": self.held, "holds": self.holds,
                "held2": self.live - len(self.out) - len(self.idle), "spare_used": self.spare_used,                "bucket_mean_outblk": [round(s / c, 1) for s, c in zip(self.sum, self.cnt)],
                "bucket_n": [round(c - PRIOR_N) for c in self.cnt]}
