"""Joint policy.

Eviction: generated-token blocks first (never reused), then least recently
idle prompt blocks, except that blocks of sessions with a request waiting in
the queue are evicted last: that request is about to reuse them.

Queue: first come first served among requests that can still meet the 2 s
TTFT target; requests that already missed it are held back. New admissions
in one pass are capped at about BURST uncached prompt tokens.
"""
import heapq

from kvpolicy.api import Policy as Base

TTFT_SLO = 2000.0
BURST = 8000.0
PROTECT_WAITING = True
SHED = 6000
CHEAP = 0             # uncached tokens per pass that barely slow decode
BURST_TRIGGER = 6000
MAX_WAIT = 0.0
COOLDOWN = 900.0  # ms between heavy passes
HARD_WAIT = 1700.0   # past this, a request ignores the cooldown


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp of live heap entry
        self.seq = 0
        self.depths = {}      # session -> {depth: cached prompt blocks}
        self.waiting_sess = set()
        self.n_held = 0
        self.n_throttled = 0
        self.n_deferred = 0
        self.cur_req = {}
        self.plen = {}
        self.end = {}
        self.missb = {}
        self.last_burst = -1e18
        self.n_bursts = 0
        self.olast = {}
        self.ocount = {}
        self.win = []

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            p = self.olast.get(r)
            if p is not None and len(self.win) < 300000:
                self.win.append(now - p)
            self.olast[r] = now
            self.ocount[r] = self.ocount.get(r, 0) + 1
            return
        if block.session is None:
            return
        s, r = block.session, block.request
        if self.cur_req.get(s) != r:
            # first block this request computes: everything the previous
            # turn had cached beyond this depth was lost
            pl = self.plen.get(s)
            if pl is not None:
                g = now - self.end.get(s, now)
                b = 0 if g < 5000 else 1 if g < 15000 else 2 if g < 40000 else 3 if g < 100000 else 4
                st = self.missb.setdefault(b, [0, 0, 0])
                st[0] += 1
                st[1] += pl
                st[2] += max(0, pl - block.depth)
            self.cur_req[s] = r
            self.plen[s] = 0
        if block.depth + 1 > self.plen.get(s, 0):
            self.plen[s] = block.depth + 1
        d = self.depths.setdefault(block.session, {})
        d[block.depth] = d.get(block.depth, 0) + 1

    def on_idle(self, block, now):
        if block.session is not None and self.cur_req.get(block.session) == block.request:
            self.end[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = 0 if block.is_output else 1
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output or block.session is None:
            return
        d = self.depths.get(block.session)
        if d is not None:
            c = d.get(block.depth, 0) - 1
            if c > 0:
                d[block.depth] = c
            else:
                d.pop(block.depth, None)
                if not d:
                    del self.depths[block.session]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        ws = self.waiting_sess if PROTECT_WAITING else ()
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) != stamp:
                continue
            if e[0] and e[4] in ws:
                deferred.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        if deferred:
            self.n_deferred += len(deferred)
            # oldest of the protected blocks go if nothing else is left
            i = 0
            while len(victims) < n and i < len(deferred):
                bid = deferred[i][2]
                del idle[bid]
                victims.append(bid)
                i += 1
            for e in deferred[i:]:
                heapq.heappush(heap, e)
        return victims

    def uncached(self, w):
        d = self.depths.get(w.session)
        if not d:
            return w.prompt_tokens
        # shared heads (system prompts) belong to other sessions, so count
        # this session's cached depths rather than a contiguous run
        lim = w.prompt_tokens // self.block_size
        k = sum(1 for x in d if x < lim)
        return w.prompt_tokens - k * self.block_size

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = set(w.session for w in waiting)
        cand, late = [], []
        pending, oldest = 0, 0.0
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if w.preempted or age < TTFT_SLO:
                u = self.uncached(w)
                if u > SHED:
                    late.append(i)
                else:
                    cand.append((i, u))
                    pending += u
                    if u > CHEAP and age > oldest:
                        oldest = age
            else:
                late.append(i)
        self.n_held += len(late)
        # a heavy prefill pass stalls every running request, so release
        # expensive prefills in bursts; cheap ones go through any pass
        burst = (running == 0 or oldest >= HARD_WAIT
                 or (now - self.last_burst >= COOLDOWN
                     and (pending >= BURST_TRIGGER or oldest >= MAX_WAIT)))
        out = []
        credit = BURST if burst else CHEAP
        for i, u in cand:
            if u <= credit or (burst and not out):
                out.append(i)
                credit -= u
            else:
                self.n_throttled += 1
        if burst and credit < BURST - CHEAP:
            self.last_burst = now
            self.n_bursts += 1
        if out or cand:
            return out
        return late

    def stats(self):
        w = sorted(self.win)
        c = sorted(self.ocount.values())
        q = (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
        return {"held": self.n_held, "throttled": self.n_throttled,
                "deferred": self.n_deferred, "bursts": self.n_bursts,
                "miss_by_gap": {("<5s", "<15s", "<40s", "<100s", ">100s")[k]: v
                                for k, v in sorted(self.missb.items())},
                "win16_ms": [round(w[int(len(w) * x)]) for x in q] if w else [],
                "win16_mean": sum(w) / len(w) if w else 0,
                "out_blocks": [c[int(len(c) * x)] for x in q] if c else [],
                "reqs_with_output": len(c)}
