"""Joint policy.

Admission: smallest estimated cost first, with aging. Cost = uncached prompt
tokens (prompt minus the session's resident prompt blocks, counted by depth)
+ OUT_WEIGHT * the session's expected output length (its past mean, shrunk
toward the global mean).

Eviction, in tiers:
  1. generated-token blocks (never reused here);
  2. stale prompt blocks: still idle after a newer request of the same session
     started computing, i.e. a tail that request did not reuse;
  3. everything else, least recently idle first (tail of a prompt before head).
Blocks of sessions that have a request waiting are skipped while anything else
is idle; if they must go, the session admitted last goes first.
"""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.4  # one ms of waiting offsets this many cost tokens
OUT_WEIGHT = 5.0          # prompt tokens equivalent to one expected output token
SHRINK = 1.0              # pseudo-requests pulling a session's output estimate to the mean
PRIOR_N, PRIOR_BLOCKS = 5, 16
STALE_FIRST = True
GAP_WEIGHT = 0.0         # rank idle blocks by predicted next use: idle time + expected gap
GAP_SHRINK = 2.0
GAP_PRIOR_MS = 5000.0

T_OUTPUT, T_STALE = -2e18, -1e18


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.seq = 0
        self.sess_depths = {}    # session -> {depth: resident prompt blocks at that depth}
        self.block_sess = {}     # id -> (session, depth), prompt blocks only
        self.sess_idle = {}      # session -> {id: None} idle prompt blocks
        self.sess_req = {}       # session -> last request seen computing
        self.waiting_sess = set()
        self.parked = {}         # waiting session -> heap entries held out of the heap
        self.sess_rank = {}      # waiting session -> position in the last order
        self.sess_out = {}       # session -> [output blocks, {requests with output}]
        self.out_blocks = 0
        self.out_reqs = {}
        self.sess_end = {}       # session -> when its last prompt block turned idle
        self.sess_gap = {}       # session -> [sum, count] of gaps from idle to next request
        self.gap_sum, self.gap_n = 0.0, 0
        self.n_stale = 0
        self.n_forced = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if block.is_output:
            so = self.sess_out.get(s)
            if so is None:
                so = self.sess_out[s] = [0, {}]
            so[0] += 1
            so[1][block.request] = None
            self.out_blocks += 1
            self.out_reqs[block.request] = None
            return
        if STALE_FIRST and self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            end = self.sess_end.get(s)
            if end is not None:
                gap = now - end
                g = self.sess_gap.get(s)
                if g is None:
                    g = self.sess_gap[s] = [0.0, 0]
                g[0] += gap
                g[1] += 1
                self.gap_sum += gap
                self.gap_n += 1
            si = self.sess_idle.pop(s, None)
            if si:
                idle, heap = self.idle, self.heap
                for bid in si:
                    st = idle.get(bid)
                    if st is not None:
                        self.seq += 1
                        heapq.heappush(heap, (T_STALE, self.seq, bid, st))
                        self.n_stale += 1
        if block.id in self.block_sess:
            return
        d = block.depth
        self.block_sess[block.id] = (s, d)
        ds = self.sess_depths.get(s)
        if ds is None:
            ds = self.sess_depths[s] = {}
        ds[d] = ds.get(d, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = T_OUTPUT
        else:
            k = now
            s = block.session
            if s is not None:
                self.sess_end[s] = now
                if GAP_WEIGHT:
                    gm = (self.gap_sum + GAP_PRIOR_MS) / (self.gap_n + 1)
                    g = self.sess_gap.get(s)
                    est = (g[0] + gm * GAP_SHRINK) / (g[1] + GAP_SHRINK) if g else gm
                    k = now - GAP_WEIGHT * est
                si = self.sess_idle.get(s)
                if si is None:
                    si = self.sess_idle[s] = {}
                si[block.id] = None
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def _forget_idle(self, block):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None:
            si = self.sess_idle.get(s)
            if si is not None:
                si.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._forget_idle(block)

    def on_evicted(self, block, now):
        self._forget_idle(block)
        sd = self.block_sess.pop(block.id, None)
        if sd is None:
            return
        s, d = sd
        ds = self.sess_depths[s]
        c = ds[d] - 1
        if c:
            ds[d] = c
        else:
            del ds[d]
            if not ds:
                del self.sess_depths[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, bsess, parked = self.waiting_sess, self.block_sess, self.parked
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) != stamp:
                continue
            if protect:
                sd = bsess.get(bid)
                if sd is not None and sd[0] in protect:
                    p = parked.get(sd[0])
                    if p is None:
                        p = parked[sd[0]] = []
                    p.append(e)
                    continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n and parked:
            # only blocks of waiting sessions are left: take the session admitted last first
            self.n_forced += 1
            rank = self.sess_rank
            for s in sorted(parked, key=lambda s: -rank.get(s, 0)):
                p = parked[s]
                p.sort()
                j = 0
                while j < len(p) and len(victims) < n:
                    e = p[j]
                    j += 1
                    if idle.get(e[2]) == e[3]:
                        del idle[e[2]]
                        victims.append(e[2])
                del p[:j]
                if not p:
                    del parked[s]
                if len(victims) >= n:
                    break
        return victims

    def _release(self, waiting_now):
        parked, heap = self.parked, self.heap
        for s in [s for s in parked if s not in waiting_now]:
            for e in parked.pop(s):
                heapq.heappush(heap, e)

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if self.parked:
            self._release(self.waiting_sess)
        if len(waiting) < 2:
            self.sess_rank = {}
            return list(range(len(waiting)))
        bs = self.block_size
        sd = self.sess_depths
        so_all = self.sess_out
        g_out = bs * (self.out_blocks + PRIOR_N * PRIOR_BLOCKS) / (len(self.out_reqs) + PRIOR_N)
        scores = []
        for i, w in enumerate(waiting):
            ds = sd.get(w.session)
            cached = len(ds) * bs if ds else 0
            cost = max(w.prompt_tokens - cached, 0)
            so = so_all.get(w.session)
            if so:
                est = (bs * so[0] + g_out * SHRINK) / (len(so[1]) + SHRINK)
            else:
                est = g_out
            cost += OUT_WEIGHT * est
            scores.append((cost - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        scores.sort()
        out = [i for _, i in scores]
        rank = {}
        for r, i in enumerate(out):
            s = waiting[i].session
            if s is not None and s not in rank:
                rank[s] = r
        self.sess_rank = rank
        return out

    def stats(self):
        gs = sorted(g[0] / g[1] for g in self.sess_gap.values())
        q = [round(gs[int(f * (len(gs) - 1))]) for f in (0.1, 0.5, 0.9)] if gs else []
        return {"stale_marked": self.n_stale, "forced": self.n_forced,
                "gap_mean_ms": self.gap_sum / max(self.gap_n, 1), "gap_sess_q10_50_90": q,
                "sessions_resident": len(self.sess_depths)}
