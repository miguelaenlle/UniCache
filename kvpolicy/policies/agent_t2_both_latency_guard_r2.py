"""Joint policy: output-first LRU eviction, shortest-uncached-prefill-first
admission with aging so the tail does not grow.

Eviction: generated-token blocks are never reused, so they go first. Prompt
blocks then leave in least recently used order (tail before head, as vLLM).

Admission: each waiting request's prefill cost is estimated as its prompt
length minus the prefix its session still has resident in the cache. Cheap
requests go first; a request that has waited longer than AGE_MS jumps ahead
of everything in arrival order, which bounds the tail.
"""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_MS = 8000.0# past this wait, a request is served in arrival order
WAIT_W = 0.3       # ms of priority credit per ms waited
DECODE_MS = 25.0    # cost of one generated token, ms
PREFILL_MS = 1.5# cost of one uncached prompt token, ms
HIT_MS = 70000.0   # an idle block counts as HIT_MS * log2(1 + hits) more recent
HIT_CAP = 8
HIT_BONUS = [HIT_MS * math.log2(1 + h) for h in range(HIT_CAP + 1)]


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}   # id -> stamp of the live heap entry
        self.seq = 0
        self.blocks = {}  # id -> (session, depth) for resident prompt blocks
        self.resident = defaultdict(lambda: defaultdict(int))  # session -> depth -> count
        self.n_order = 0
        self.n_reorder = 0
        self.n_protected = 0
        self.q_calls = self.q_run_sum = self.q_not_full = self.q_idle_blocks = 0
        self.h_age, self.e_age = [], []
        self.h_hits, self.e_hits = [0] * 6, [0] * 6
        self.e_depth0 = 0
        self.waiting_sessions = set()
        self.parked = defaultdict(list)  # session -> heap entries held back while it waits
        # output length per session, in blocks
        self.cur = {}    # session -> [request, output blocks so far]
        self.ema = {}    # session -> smoothed output blocks of finished turns
        self.g_sum = 0.0
        self.g_n = 0
        self.pairs = []  # (previous turn, this turn) output blocks, for stats

    def note_request(self, block):
        s = block.session
        c = self.cur.get(s)
        if c is None:
            c = self.cur[s] = [block.request, 0]
        elif c[0] != block.request:
            done = c[1]
            self.g_sum += done
            self.g_n += 1
            prev = self.ema.get(s)
            if prev is not None and len(self.pairs) < 20000:
                self.pairs.append((prev, done))
            self.ema[s] = done if prev is None else 0.5 * prev + 0.5 * done
            c[0] = block.request
            c[1] = 0
        return c

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is None:
            return
        c = self.note_request(block)
        if block.is_output:
            c[1] += 1
            return
        self.blocks[block.id] = (block.session, block.depth)
        self.resident[block.session][block.depth] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        cls = 0 if block.is_output else 1
        t = now + HIT_BONUS[min(block.hits, HIT_CAP)]
        heapq.heappush(self.heap, (cls, t, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle and block.idle_since is not None and not block.is_output:
            self.h_age.append(now - block.idle_since)
            self.h_hits[min(block.hits, 5)] += 1

    def on_evicted(self, block, now):
        if not block.is_output and block.idle_since is not None:
            self.e_age.append(now - block.idle_since)
            self.e_hits[min(block.hits, 5)] += 1
            self.e_depth0 += block.depth == 0
        self.idle.pop(block.id, None)
        info = self.blocks.pop(block.id, None)
        if info is not None:
            s, d = info
            r = self.resident[s]
            r[d] -= 1
            if r[d] <= 0:
                del r[d]
                if not r:
                    del self.resident[s]

    def select_victims(self, n, now):
        """Least recently used, but prompt blocks of a session with a request
        in the queue are kept unless nothing else is left."""
        victims, heap, idle = [], self.heap, self.idle
        protect, parked = self.waiting_sessions, self.parked
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[3], e[4]
            if idle.get(bid) != stamp:
                continue
            if e[0] == 1 and e[5] in protect:
                parked[e[5]].append(e)  # back in the heap once it leaves the queue
                self.n_protected += 1
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n and parked:
            # nothing unprotected left: fall back to the oldest parked blocks
            rest = sorted(e for es in parked.values() for e in es if idle.get(e[3]) == e[4])
            parked.clear()
            for e in rest:
                if len(victims) < n:
                    del idle[e[3]]
                    victims.append(e[3])
                else:
                    parked[e[5]].append(e)
        return victims

    def unpark(self, sessions):
        heap, idle = self.heap, self.idle
        for s in sessions:
            for e in self.parked.pop(s, ()):
                if idle.get(e[3]) == e[4]:
                    heapq.heappush(heap, e)

    def cached_tokens(self, w):
        r = self.resident.get(w.session) if w.session is not None else None
        if not r:
            return 0
        nb = w.prompt_tokens // self.block_size
        d = 0
        while d < nb and d in r:
            d += 1
        return d * self.block_size

    def predict_out_blocks(self, w):
        """Output blocks expected from this request, from its session's past turns."""
        c = self.cur.get(w.session)
        if c is None:
            return self.g_sum / self.g_n if self.g_n else 3.0
        prev = self.ema.get(w.session)
        if c[0] == w.request:  # not normally the case for a waiting request
            return prev if prev is not None else self.g_sum / max(1, self.g_n)
        last = c[1]
        return last if prev is None else 0.5 * prev + 0.5 * last

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        if waiting:
            self.q_calls += 1
            self.q_run_sum += running
            if running < 32:
                self.q_not_full += 1
                self.q_idle_blocks += len(self.idle)
        ws = {w.session for w in waiting}
        if self.parked:
            gone = [s for s in self.parked if s not in ws]
            if gone:
                self.unpark(gone)
        self.waiting_sessions = ws
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        old, rest = [], []
        bs = self.block_size
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if w.preempted or waited >= AGE_MS:
                old.append(i)
            else:
                out_tok = self.predict_out_blocks(w) * bs + bs / 2
                cost = (out_tok * DECODE_MS
                        + (w.prompt_tokens - self.cached_tokens(w)) * PREFILL_MS)
                rest.append((cost - WAIT_W * waited, i))
        rest.sort()
        out = old + [i for _, i in rest]
        if out != list(range(len(waiting))):
            self.n_reorder += 1
        return out

    def stats(self):
        def q(xs):
            xs = sorted(xs)
            return [round(xs[int(len(xs) * f)]) for f in (0.1, 0.5, 0.9, 0.99)] if xs else []
        p = self.pairs
        out = {"orders": self.n_order, "reordered": self.n_reorder,
               "sessions_resident": len(self.resident),
               "turns_seen": self.g_n, "protected": self.n_protected,
               "idle_hit_age_q": q(self.h_age), "evict_age_q": q(self.e_age),
               "idle_hit_n": len(self.h_age), "evict_n": len(self.e_age),
               "idle_hit_by_prior_hits": self.h_hits, "evict_by_prior_hits": self.e_hits,
               "evict_depth0": self.e_depth0,
               "queued_calls": self.q_calls,
               "queued_mean_running": self.q_run_sum / max(1, self.q_calls),
               "queued_not_full": self.q_not_full,
               "queued_not_full_mean_idle_blocks": self.q_idle_blocks / max(1, self.q_not_full),
               "mean_out_blocks": self.g_sum / max(1, self.g_n),
               "sessions": len(self.cur), "pairs": len(p)}
        if len(p) > 2:
            xs = [a for a, _ in p]
            ys = [b for _, b in p]
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            cov = sum((a - mx) * (b - my) for a, b in p)
            vx = sum((a - mx) ** 2 for a in xs)
            vy = sum((b - my) ** 2 for b in ys)
            out["corr_prev_next"] = cov / max(1e-9, (vx * vy) ** 0.5)
            out["mean_abs_err_ema"] = sum(abs(a - b) for a, b in p) / len(p)
            out["mean_abs_err_global"] = sum(abs(my - b) for b in ys) / len(ys)
            ys.sort()
            out["out_blocks_p10_50_90_99"] = [ys[int(len(ys) * q)] for q in (0.1, 0.5, 0.9, 0.99)]
        return out
