"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by
idle time plus a bonus for blocks likely to be reused: blocks already hit
(shared prefixes) and blocks of sessions that have already had a follow-up turn.
Admission: first come first served."""
import heapq
import statistics
from collections import defaultdict

from kvpolicy.api import Policy as Base

B_HIT = 120000.0   # ms of extra life for a block that has been reused
B_SESS = 60000.0  # ms of extra life for a block of a multi-turn session
MEAN_OUT = 13.5    # output blocks of a first turn
MEAN_LATER = 19.5# prior output blocks of a later turn
PRIOR_K = 0.8      # weight of the prior against each past turn of the session
AGE = 0.0001
T_MAX = 60000.0      # ms of waiting after which a request goes ahead of all others


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.heap = []
        self.live = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.req_turn = {}   # request -> turn within its session (0 = first)
        self.turns = defaultdict(int)
        self.calls = 0
        self.gaps = defaultdict(lambda: [0, 0.0])
        self.ev = defaultdict(lambda: [0, 0.0])
        self.nohit = defaultdict(int)
        self.idles = defaultdict(int)
        self.icls = {}
        self.anyhit = defaultdict(int)
        self.runhist = defaultdict(int)
        self.outb = defaultdict(int)     # request -> output blocks
        self.req_sess = {}
        self.pred = {}       # request -> predicted output blocks
        self.last_req = {}   # session -> its latest request
        self.hist = {}       # session -> its requests so far
        self.earlier = {}    # request -> earlier requests of its session
        self.prev_wait = {}
        self.waits = defaultdict(lambda: [0, 0.0, 0.0, 0])

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.outb[block.request] += 1
            self.idle_out[block.id] = None
            return
        c = self.cls(block)
        self.icls[block.id] = c
        self.idles[c] += 1
        key = now
        if block.hits > 0:
            key += B_HIT
        elif self.req_turn.get(block.request, 0) > 0:
            key += B_SESS
        self.seq += 1
        self.live[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if not block.is_output:
            self.anyhit[block.hits] += 1
        if was_idle and not block.is_output and block.idle_since is not None:
            g = self.gaps[self.icls.get(block.id, "?")]
            g[0] += 1
            g[1] += now - block.idle_since
        self.idle_out.pop(block.id, None)
        self.live.pop(block.id, None)

    def cls(self, block):
        c = "hit" if block.hits > 0 else ("sess" if self.req_turn.get(block.request, 0) > 0 else "new")
        d = block.depth
        return c + ("0" if d < 4 else "1" if d < 16 else "2" if d < 48 else "3")

    def on_evicted(self, block, now):
        if not block.is_output:
            e = self.ev[self.cls(block)]
            e[0] += 1
            if block.idle_since is not None:
                e[1] += now - block.idle_since
            if block.hits == 0:
                self.nohit[self.cls(block)] += 1
        self.idle_out.pop(block.id, None)
        self.live.pop(block.id, None)

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            if len(out) >= n:
                return out
            out.append(bid)
        heap, live = self.heap, self.live
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        if waiting:
            self.runhist[running] += 1
        for w in waiting:
            if w.request not in self.req_turn:
                t = 0
                if w.session is not None:
                    t = self.turns[w.session]
                    self.turns[w.session] = t + 1
                self.req_turn[w.request] = t
                self.req_sess[w.request] = (w.session, t, w.prompt_tokens)
                if w.session is not None:
                    h = self.hist.get(w.session)
                    if h is None:
                        h = self.hist[w.session] = []
                    self.earlier[w.request] = tuple(h)
                    h.append(w.request)
        cur = {}
        for w in waiting:
            cur[w.request] = w.first_seen
        for r, fs in self.prev_wait.items():
            if r not in cur:
                p = self.pred.get(r, 0)
                k = "w%02d" % min(int(p // 4) * 4, 40)
                a = self.waits[k]
                wt = now - fs
                a[0] += 1
                a[1] += wt
                if wt > a[2]:
                    a[2] = wt
                if wt > 10000:
                    a[3] += 1
        self.prev_wait = cur
        if len(waiting) < 2:
            return list(range(len(waiting)))
        earlier, outb, pred = self.earlier, self.outb, self.pred

        def score(i):
            w = waiting[i]
            age = now - w.first_seen
            if age > T_MAX:
                return -1e9 - age  # waited too long: oldest first, ahead of all
            e = earlier.get(w.request)
            if e:
                p = (PRIOR_K * MEAN_LATER + sum(outb.get(r, 0) for r in e)) / (PRIOR_K + len(e))
            else:
                p = MEAN_OUT
            pred[w.request] = p
            return p - age * AGE

        return sorted(range(len(waiting)), key=score)

    def stats(self):
        out = {}
        for c in sorted(self.idles):
            g = self.gaps.get(c, [0, 0])
            e = self.ev.get(c, [0, 0])
            out[c] = "idle %d reuse %d gap %d evicted %d age %d" % (
                self.idles[c], g[0], g[1] / max(g[0], 1), e[0], e[1] / max(e[0], 1))
        out["runhist"] = dict(sorted(self.runhist.items()))
        for k in sorted(self.waits):
            a = self.waits[k]
            out[k] = "n %d mean %d max %d over10s %d" % (a[0], a[1] / a[0], a[2], a[3])
        # correlation of output blocks between consecutive turns of a session
        by = {}
        for r, (s, t, p) in self.req_sess.items():
            if s is not None:
                by[(s, t)] = self.outb.get(r, 0)
        xs, ys = [], []
        for (s, t), o in by.items():
            if (s, t + 1) in by:
                xs.append(o)
                ys.append(by[(s, t + 1)])
        out["pairs"] = len(xs)
        if len(xs) > 2:
            out["corr_next"] = round(statistics.correlation(xs, ys), 3)
        sess_none = sum(1 for s, _, _ in self.req_sess.values() if s is None)
        out["no_session"] = sess_none
        ps = [p for _, _, p in self.req_sess.values()]
        os_ = [self.outb.get(r, 0) for r in self.req_sess]
        out["corr_prompt_out"] = round(statistics.correlation(ps, os_), 3) if len(ps) > 2 else None
        return out
