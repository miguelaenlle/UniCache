"""Joint policy: LRU eviction with output blocks first, plus
shortest-estimated-prefill-first admission with aging.

Eviction: generated-token blocks go first (never reused). Prompt blocks are
ranked by when they turned idle (LRU), tail before head within a request.
Blocks of a session that has a request waiting are skipped while others remain.

Admission: estimate each waiting request's uncached prefill from what its
session still has cached, and admit the cheapest first; waiting time earns a
discount so long prompts are not starved.
"""
import heapq
import math

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 2.0  # waiting 1 ms is worth this many prefill tokens
STARVE_MS = 1000.0        # past this wait a request goes first, in arrival order
PROTECT_WAITING = True
FIRST_TURN_FIRST = True   # a session's first request jumps the queue
# Sessions end most often in their first turns: a prompt block of a session with
# fewer than `lim` turns so far is ranked as if it turned idle `pen` ms earlier.
TURN_PENALTY = ((5, 40000.0), (10, 15000.0), (20, 0.0), (1 << 30, 5000.0))


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_depth = {}     # session -> cached prompt blocks (approx)
        self.block_sess = {}     # id -> session of a cached prompt block
        self.waiting_sess = set()
        self.last_now = None
        self.seen = set()
        self.last_end = {}
        self.hist = {}
        self.prev_lg = {}
        self.pairs = []
        self.prompt_len = {}
        self.growth = []
        self.turns = {}
        self.st = {"calls": 0, "dt_sum": 0.0, "run_sum": 0, "wait_sum": 0, "nonempty": 0,
                   "full_slots": 0, "idle_blocks_sum": 0}

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output:
            s = block.session
            self.block_sess[block.id] = s
            self.sess_depth[s] = self.sess_depth.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = 0 if block.is_output else 1
        t = now
        if k:
            self.last_end[block.session] = now
            nt = self.turns.get(block.session, 0)
            for lim, pen in TURN_PENALTY:
                if nt < lim:
                    t -= pen
                    break
        heapq.heappush(self.heap, (k, t,-block.depth, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.block_sess.pop(block.id, 0)
        if s != 0:
            self.sess_depth[s] = self.sess_depth.get(s, 1) - 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        ws = self.waiting_sess if PROTECT_WAITING else ()
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[4], e[5]
            if idle.get(bid) != stamp:
                continue
            if e[6] in ws and e[6] is not None:
                deferred.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        i = 0
        while len(victims) < n and i < len(deferred):
            e = deferred[i]
            i += 1
            del idle[e[4]]
            victims.append(e[4])
        for e in deferred[i:]:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting}
        known = self.sess_depth
        for w in waiting:
            if w.request in self.seen:
                continue
            self.seen.add(w.request)
            s = w.session
            self.turns[s] = self.turns.get(s, 0) + 1
            last = self.last_end.get(s)
            if last is None:
                continue
            g = max(now - last, 1.0)
            b = min(int(math.log2(g)), 30)
            self.hist[b] = self.hist.get(b, 0) + 1
            lg = math.log(g)
            p = self.prev_lg.get(s)
            if p is not None:
                self.pairs.append((p, lg))
            self.prev_lg[s] = lg
            pr = self.prompt_len.get(s)
            if pr is not None:
                self.growth.append(w.prompt_tokens - pr)
            self.prompt_len[s] = w.prompt_tokens
        st = self.st
        st["calls"] += 1
        if self.last_now is not None:
            st["dt_sum"] += now - self.last_now
        self.last_now = now
        st["run_sum"] += running
        st["wait_sum"] += len(waiting)
        if waiting:
            st["nonempty"] += 1
            if running >= 32:
                st["full_slots"] += 1
            st["idle_blocks_sum"] += len(self.idle)
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        scored = []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if w.preempted or waited > STARVE_MS or (FIRST_TURN_FIRST and w.session not in known):
                scored.append((-1e12 - waited, i))
                continue
            cached = 0
            if w.session is not None:
                cached = min(self.sess_depth.get(w.session, 0) * bs, w.prompt_tokens)
            cost = w.prompt_tokens - cached
            scored.append((cost - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        scored.sort()
        return [i for _, i in scored]

    def stats(self):
        st = self.st
        c = max(st["calls"], 1)
        ne = max(st["nonempty"], 1)
        ps = self.pairs
        corr = None
        if len(ps) > 10:
            mx = sum(a for a, _ in ps) / len(ps)
            my = sum(b for _, b in ps) / len(ps)
            sxy = sum((a - mx) * (b - my) for a, b in ps)
            sxx = sum((a - mx) ** 2 for a, _ in ps)
            syy = sum((b - my) ** 2 for _, b in ps)
            corr = round(sxy / math.sqrt(sxx * syy), 3)
        gr = sorted(self.growth)
        q = (lambda p: gr[int(p * (len(gr) - 1))]) if gr else (lambda p: None)
        th = {}
        for t in self.turns.values():
            b = min(t // 5 * 5, 100)
            th[b] = th.get(b, 0) + 1
        fp = {}
        for s, p in self.prompt_len.items():
            b = min(int(math.log2(max(p, 1))), 20)
            fp[b] = fp.get(b, 0) + 1
        return {"turns_hist_by5": dict(sorted(th.items())), "final_prompt_log2": dict(sorted(fp.items())),
                "gap_hist_log2ms": dict(sorted(self.hist.items())), "loggap_lag1_corr": corr,
                "growth_p10_p50_p90": [q(0.1), q(0.5), q(0.9)],
                "growth_neg_frac": round(sum(1 for x in gr if x < 0) / max(len(gr), 1), 3),
                "pass_ms": round(st["dt_sum"] / c, 2), "running": round(st["run_sum"] / c, 2),
                "waiting": round(st["wait_sum"] / c, 2), "nonempty_frac": round(ne / c, 3),
                "full_slots_frac_when_waiting": round(st["full_slots"] / ne, 3),
                "idle_blocks_when_waiting": round(st["idle_blocks_sum"] / ne, 1)}
