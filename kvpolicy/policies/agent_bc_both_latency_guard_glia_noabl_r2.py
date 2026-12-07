"""Eviction: generated-token blocks first (never reused), then prompt blocks by
idle time plus a bonus for blocks of sessions that have shown more than one
request (or blocks already reused). Admission: requests waiting > AGE_MS first
(arrival order), the rest shortest uncomputed prompt first.
Collects traffic statistics in stats()."""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MS = 180000.0   # never-hit blocks of multi-request sessions
HIT_BONUS_MS = 600000.0   # blocks already reused (re-hit 63% of the time, sub 7)
AGE_MS = 1e18             # age guard; 15 s up to sub 12
OUTPUT_FIRST = True
BUDGET = 8192
SLOTS = 32
PLIM = (512, 2048, 4096)


def pclass(pt):
    b = 0
    while b < 3 and pt >= PLIM[b]:
        b += 1
    return b


def tclass(t):
    return 0 if t == 1 else 1 if t <= 5 else 2 if t <= 20 else 3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}       # id -> stamp of the live heap entry
        self.why = {}        # idle id -> 1 bonus because already hit, 2 because multi-turn session
        self.seq = 0
        self.hid = {}        # idle id -> min(hits, 4) when it turned idle (stats)
        self.hcnt = [[0, 0] for _ in range(4)]   # by hits 1,2,3,4+: [idle events, idle hits]
        self.sess_req = {}   # session -> (last request seen, number of requests)
        self.s = {"hits": 0, "hits_idle": 0, "hits_prot_hit": 0, "hits_prot_multi": 0,
                  "idle_prot_hit": 0, "idle_prot_multi": 0, "idle_plain": 0,
                  "evict_prot": 0, "evict_prompt": 0, "evict_neverhit": 0,
                  "guard_calls": 0}
        self.gap = [0] * 8   # idle->hit gap buckets: <1s,<5s,<15s,<30s,<60s,<120s,<300s,more
        # queue instrumentation
        self.req = {}        # request -> (prompt class, turn class, first_seen)
        self.sturn = {}      # session -> requests seen in the queue
        self.promoted = set()
        self.done = set()    # requests whose first admission was recorded
        self.preempts = 0
        self.worst = [0, None]   # longest first-admission wait, (prompt cls, turn cls, promoted)
        self.waits = ([[] for _ in range(4)], [[] for _ in range(4)])
        self.prev = None     # (now, running, ordered list of (request, uncomputed))
        self.stop = {"empty": 0, "slots": 0, "budget": 0, "kv": 0}
        self.run_hist = [0] * 5   # running when queue non-empty: <8,<16,<24,<32,32

    def multi(self, block):
        r = self.sess_req.get(block.session)
        return r is not None and r[1] >= 2

    # ---- cache ----
    def on_cached(self, block, now):
        sess = block.session
        if sess is None:
            return
        r = self.sess_req.get(sess)
        if r is None:
            self.sess_req[sess] = (block.request, 1)
        elif r[0] != block.request:
            self.sess_req[sess] = (block.request, r[1] + 1)

    def on_idle(self, block, now):
        if block.is_output:
            key = -1e18 + now if OUTPUT_FIRST else now
        elif block.hits > 0 or self.multi(block):
            w = 1 if block.hits > 0 else 2
            if w == 1:
                h = min(block.hits, 4)
                self.hcnt[h - 1][0] += 1
                self.hid[block.id] = h
                key = now + HIT_BONUS_MS
            else:
                key = now + BONUS_MS
            self.why[block.id] = w
            self.s["idle_prot_hit" if w == 1 else "idle_prot_multi"] += 1
        else:
            key = now
            self.s["idle_plain"] += 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        s = self.s
        s["hits"] += 1
        if was_idle:
            s["hits_idle"] += 1
            w = self.why.pop(block.id, 0)
            if w == 1:
                s["hits_prot_hit"] += 1
                self.hcnt[self.hid.pop(block.id) - 1][1] += 1
            elif w == 2:
                s["hits_prot_multi"] += 1
            g = (now - block.idle_since) / 1000.0
            i = 0
            for lim in (1, 5, 15, 30, 60, 120, 300):
                if g < lim:
                    break
                i += 1
            self.gap[i] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output:
            self.s["evict_prompt"] += 1
            if block.hits == 0:
                self.s["evict_neverhit"] += 1
                if self.multi(block):
                    self.s["evict_prot"] += 1
        self.idle.pop(block.id, None)
        self.why.pop(block.id, None)
        self.hid.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def _account(self, waiting, now):
        present = set(w.request for w in waiting)
        p = self.prev
        if p is not None:
            pnow, prun, plist = p
            admitted = 0
            used = prun   # decode tokens of running requests share the budget
            nxt = None
            for r, unc in plist:
                if r in present:
                    nxt = unc
                    break
                admitted += 1
                used += unc
                if r in self.done:
                    self.preempts += 1
                    continue
                self.done.add(r)
                pc, tc, fs = self.req[r]
                self.waits[0][pc].append(pnow - fs)
                self.waits[1][tc].append(pnow - fs)
                if pnow - fs > self.worst[0]:
                    self.worst = [pnow - fs, (pc, tc, r in self.promoted)]
            if nxt is None:
                self.stop["empty"] += 1
            elif prun + admitted >= SLOTS:
                self.stop["slots"] += 1
            elif used + nxt > BUDGET:
                self.stop["budget"] += 1
            else:
                self.stop["kv"] += 1
        for w in waiting:
            if w.request not in self.req:
                t = self.sturn.get(w.session, 0) + 1 if w.session is not None else 1
                if w.session is not None:
                    self.sturn[w.session] = t
                self.req[w.request] = (pclass(w.prompt_tokens), tclass(t), w.first_seen)

    def order(self, waiting, running, now):
        self._account(waiting, now)
        if waiting:
            self.run_hist[min(running // 8, 4)] += 1
        old, young = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > AGE_MS:
                old.append(i)
                self.promoted.add(w.request)
            else:
                young.append((w.prompt_tokens - w.computed_tokens, i))
        if old and young:
            self.s["guard_calls"] += 1
        young.sort()
        old.extend(i for _, i in young)
        res = old
        self.prev = (now, running,
                     [(waiting[i].request, waiting[i].prompt_tokens - waiting[i].computed_tokens)
                      for i in res])
        return res

    def stats(self):
        d = dict(self.s)
        d["gap_hist"] = self.gap
        d["idle_vs_rehit_by_hits_1_2_3_4plus"] = self.hcnt
        d["sessions"] = len(self.sess_req)
        d["guard_promoted_requests"] = len(self.promoted)
        d["admit_stop"] = self.stop
        d["readmissions"] = self.preempts
        d["worst_wait_ms_pclass_tclass_promoted"] = [round(self.worst[0]), self.worst[1]]
        d["running_when_queue_hist_lt8_16_24_32_eq32"] = self.run_hist

        def summ(xs):
            if not xs:
                return [0, 0, 0]
            xs = sorted(xs)
            return [len(xs), round(sum(xs) / len(xs)), round(xs[int(0.99 * (len(xs) - 1))])]
        d["wait_by_prompt_n_mean_p99"] = {n: summ(x) for n, x in
                                          zip(("<512", "512-2k", "2k-4k", ">=4k"), self.waits[0])}
        d["wait_by_turn_n_mean_p99"] = {n: summ(x) for n, x in
                                        zip(("1", "2-5", "6-20", "21+"), self.waits[1])}
        return d
