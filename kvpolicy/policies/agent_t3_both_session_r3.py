"""Session-aware joint policy.

Queue: requests from sessions already seen before (a later turn, so the session
is known to be multi-turn) go first; within a tier, shorter uncached work first.
Cache: generated-token blocks go first, then blocks of sessions seen once, then
blocks of known multi-turn sessions, each least recently used first (with a
time bonus for multi-turn sessions instead of a hard tier)."""
import heapq

from kvpolicy.api import Policy as Base

MULTI_BONUS_MS = 60000.0
SINGLE_BONUS_MS = 0.0
LIKELY_LEN = 192
MAX_RUNNING = 32
RESERVE = 3
LOW_TOKENS = 2048


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_reqs = {}   # session -> set of request ids seen
        self.req_turn = {}    # request -> turn index in its session (1-based)
        self.n_multi_reqs = 0
        self.t1len = {}
        self.prev = {}
        self.waits = {}
        self.npre = 0
        self.runhist = {}
        self.worst = []
        self.fc = {}
        self.end = {}
        self.odepth = {}
        self.arr = {}
        self.npass = {}
        self.plen = {}
        self.xhit = [0, 0]  # turn-1 hits on other sessions' blocks: [single, multi]

    # ---- helpers ----
    def _see(self, request, session):
        if request in self.req_turn or session is None:
            return
        s = self.sess_reqs.get(session)
        if s is None:
            s = self.sess_reqs[session] = set()
        s.add(request)
        self.req_turn[request] = len(s)
        if len(s) > 1:
            self.n_multi_reqs += 1

    def _key(self, block, now):
        if block.is_output:
            return -1e18
        s = self.sess_reqs.get(block.session)
        n = len(s) if s else 0
        likely = n > 1 or self.t1len.get(block.session, 1 << 30) < LIKELY_LEN
        bonus = MULTI_BONUS_MS if likely else SINGLE_BONUS_MS
        return now + bonus

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None:
            self._see(block.request, block.session)
        if block.request not in self.fc:
            self.fc[block.request] = now

    def on_idle(self, block, now):
        if block.is_output:
            self.end[block.request] = now
            if block.depth > self.odepth.get(block.request, -1):
                self.odepth[block.request] = block.depth
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self._key(block, now), -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            item = heapq.heappop(heap)
            bid, stamp = item[3], item[4]
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        keys = []
        for i, w in enumerate(waiting):
            self._see(w.request, w.session)
            turn = self.req_turn.get(w.request, 1)
            if w.preempted:
                tier = 0
            elif turn > 1:
                tier = 1
            elif w.prompt_tokens < LIKELY_LEN:
                tier = 2
            else:
                tier = 3
            if turn == 1 and w.session not in self.t1len:
                self.t1len[w.session] = w.prompt_tokens
            keys.append((tier, w.prompt_tokens - w.computed_tokens, w.first_seen, i))
        cur = {w.request: (w.first_seen, w.session, self.req_turn.get(w.request, 1)) for w in waiting}
        for r, v in self.prev.items():
            if r not in cur:
                self.waits[r] = (now - v[0], v[1], v[2])
                if v[2] > 1 and now - v[0] > 10000:
                    self.worst.append((round(now - v[0]), round(v[0]), round(now), self.npass.get(r, 0), self.plen.get(r)))
        for w in waiting:
            if w.request not in self.arr:
                self.arr[w.request] = w.first_seen
            self.npass[w.request] = self.npass.get(w.request, 0) + 1
            self.plen[w.request] = w.prompt_tokens
        self.prev = cur
        if any(v[2] > 1 for v in cur.values()):
            self.runhist[running] = self.runhist.get(running, 0) + 1
        self.npre += sum(1 for w in waiting if w.preempted)
        keys.sort()
        out = []
        room = MAX_RUNNING - RESERVE - running
        budget = LOW_TOKENS
        for k in keys:
            if k[0] == 3:
                if room <= 0 or (k[1] > budget and budget < LOW_TOKENS):
                    break
                room -= 1
                budget -= k[1]
            else:
                room -= 1
            out.append(k[3])
        return out

    def stats(self):
        multi = sum(1 for s in self.sess_reqs.values() if len(s) > 1)
        agg = {"later": [0, 0.0], "t1multi": [0, 0.0], "t1single": [0, 0.0]}
        for r, (wt, sess, turn) in self.waits.items():
            if turn > 1:
                k = "later"
            elif len(self.sess_reqs.get(sess, ())) > 1:
                k = "t1multi"
            else:
                k = "t1single"
            agg[k][0] += 1
            agg[k][1] += wt
        agg = {k: (v[0], round(v[1] / max(v[0], 1))) for k, v in agg.items()}
        agg["preempted_passes"] = self.npre
        lw = sorted(v[0] for v in self.waits.values() if v[2] > 1)
        if lw:
            agg["later_pcts"] = [round(lw[int(q * (len(lw) - 1))]) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]
        ph = {}
        for r, a in self.arr.items():
            if r not in self.fc or r not in self.end:
                continue
            sess = None
            turn = self.req_turn.get(r, 1)
            for_multi = False
            # find session via waits record
            wr = self.waits.get(r)
            if wr is not None:
                sess = wr[1]
                for_multi = len(self.sess_reqs.get(sess, ())) > 1
            k = "later" if turn > 1 else ("t1multi" if for_multi else "t1single")
            e = ph.setdefault(k, [0, 0.0, 0.0, 0.0, 0.0])
            e[0] += 1
            e[1] += self.fc[r] - a
            e[2] += self.end[r] - a
            e[3] += self.plen.get(r, 0)
            e[4] += self.odepth.get(r, 0) * 16 - self.plen.get(r, 0)
        agg["phase_n_firstblk_total_plen_outtok"] = {k: [v[0]] + [round(x / v[0]) for x in v[1:]] for k, v in ph.items()}
        h = {}
        for sess, L in self.t1len.items():
            m = 1 if len(self.sess_reqs.get(sess, ())) > 1 else 0
            e = h.setdefault(min(L // 32, 12) * 32, [0, 0])
            e[m] += 1
        return {"waits": agg, "t1len_single_multi": h,"sessions": len(self.sess_reqs), "multi_sessions": multi,
                "multi_reqs": self.n_multi_reqs}
