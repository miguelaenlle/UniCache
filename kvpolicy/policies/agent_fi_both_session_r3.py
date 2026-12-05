"""Session-aware joint policy.

Eviction, in order:
  1. generated-token blocks (never reused);
  2. prompt blocks of sessions that look single-request (one request seen and
     a first prompt outside 4k-8k tokens, where multi-turn sessions start);
  3. blocks of multi-turn sessions, a whole session at a time, deepest block
     first so the remaining prefix stays usable. Sessions idle longer than
     DEAD ms (follow-ups usually come within 2 s) go first, oldest first; then
     live sessions in LIVE order.
Admission: follow-up turns of known sessions first, FCFS within each class.
"""
from kvpolicy.api import Policy as Base

DEAD = 3000.0
ORDER_OLDEST = True
LIVE = "lru"  # or "mru": evict the most recently idled live session first
GATE = 0.8
RCAP = 16  # first turns are not admitted beyond this many running requests
MID = True  # likely multi-turn first turns go before other first turns # share of the cache first turns may fill; None disables the gate
SMALL = 32   # first turns up to this many blocks always pass


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # output blocks, oldest idle first
        self.one_idle = {}   # single-request prompt blocks, oldest idle first
        self.sess_idle = {}  # session -> {block id: depth}
        self.sess_last = {}  # session -> last time one of its blocks turned idle
        self.where = {}      # session block id -> its session
        self.sess_reqs = {}  # session -> set of request ids seen
        self.first_len = {}  # session -> first prompt length
        self.inq = {}
        self.wait = {"k": [0, 0.0], "m": [0, 0.0], "f": [0, 0.0]}
        self.cov = [0, 0.0, 0]
        self.max_gap = 0
        self.last_len = {}
        self.sess_start = {}
        self.held = 0  # cached blocks some running request holds
        self.n_held_back = 0

    def _note(self, session, request):
        if session is None:
            return
        s = self.sess_reqs.get(session)
        if s is None:
            s = self.sess_reqs[session] = set()
        s.add(request)

    def _multi(self, session):
        s = self.sess_reqs.get(session)
        if s and len(s) >= 2:
            return True
        L = self.first_len.get(session)
        return L is not None and 4096 <= L < 8192

    # ---- cache ----
    def on_cached(self, block, now):
        self._note(block.session, block.request)
        self.held += 1

    def on_idle(self, block, now):
        self.held -= 1
        s = block.session
        if block.is_output:
            self.out_idle[block.id] = None
        elif s is None or not self._multi(s):
            self.one_idle[block.id] = None
        else:
            d = self.sess_idle.get(s)
            if d is None:
                d = self.sess_idle[s] = {}
            d[block.id] = block.depth
            self.sess_last[s] = now
            self.where[block.id] = s

    def _drop(self, bid):
        if bid in self.where:
            s = self.where.pop(bid)
            d = self.sess_idle.get(s)
            if d is not None:
                d.pop(bid, None)
                if not d:
                    del self.sess_idle[s]
        elif bid in self.out_idle:
            del self.out_idle[bid]
        else:
            self.one_idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.held += 1
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        out = []
        for tier in (self.out_idle, self.one_idle):
            for bid in tier:
                out.append(bid)
                if len(out) >= n:
                    return out
        last = self.sess_last
        sess = sorted(self.sess_idle, key=last.get)
        cut = now - DEAD
        dead = [s for s in sess if last[s] < cut]
        live = [s for s in sess if last[s] >= cut]
        if LIVE == "mru":
            live.reverse()
        elif LIVE == "young":
            start = self.sess_start
            live.sort(key=lambda s: start.get(s, now), reverse=True)
        for s in dead + live:
            d = self.sess_idle[s]
            for bid in sorted(d, key=d.get, reverse=True):
                out.append(bid)
                if len(out) >= n:
                    return out
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        known, mid, fresh = [], [], []
        cur = {}
        for w in waiting:
            cur[w.request] = w
        for r, (t0, cls) in list(self.inq.items()):
            if r not in cur:
                del self.inq[r]
                a = self.wait[cls]
                a[0] += 1
                a[1] += now - t0
        for i, w in enumerate(waiting):
            s = w.session
            if s is not None and s not in self.first_len:
                self.first_len[s] = w.prompt_tokens
                self.sess_start[s] = now
            self._note(s, w.request)
            if w.request not in self.inq:
                k = s is not None and len(self.sess_reqs[s]) >= 2
                self.inq[w.request] = (now, "k" if k else ("m" if self._multi(s) else "f"))
                if k:
                    d = self.sess_idle.get(s)
                    c = len(d) * 16 if d else 0
                    self.cov[0] += 1
                    self.cov[1] += c / max(1, w.prompt_tokens)
                    self.cov[2] += self.last_len.get(s, 0) / max(1, w.prompt_tokens)
            if s is not None:
                self.last_len[s] = w.prompt_tokens
            if s is not None and len(self.sess_reqs[s]) >= 2:
                known.append(i)
            elif MID and self._multi(s):
                mid.append(i)
            else:
                fresh.append(i)
        fresh = mid + fresh
        if ORDER_OLDEST:
            start = self.sess_start
            known.sort(key=lambda i: start[waiting[i].session])
        if GATE is None or not fresh:
            return known + fresh
        # Hold back long first turns that would push live sessions out of the cache.
        cut = now - DEAD
        last = self.sess_last
        used = self.held
        for s, d in self.sess_idle.items():
            if last[s] >= cut:
                used += len(d)
        for i in known:
            used += waiting[i].prompt_tokens // 16
        room = self.capacity_blocks * GATE - used
        keep = []
        slots = RCAP - running - len(known)
        for i in fresh:
            need = waiting[i].prompt_tokens // 16 + 1
            if len(keep) >= slots:
                self.n_held_back += 1
            elif need <= SMALL or need <= room:
                keep.append(i)
                room -= need
            else:
                self.n_held_back += 1
        return known + keep

    def stats(self):
        w = {k: (round(v[1] / v[0]) if v[0] else 0, v[0]) for k, v in self.wait.items()}
        n = max(1, self.cov[0])
        return {"wait_ms": w, "followup_cached_frac": self.cov[1] / n,
                "followup_prev_frac": self.cov[2] / n, "held_back": self.n_held_back, "held_now": self.held}
