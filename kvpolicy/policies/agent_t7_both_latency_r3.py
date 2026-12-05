"""Joint policy: cache-aware eviction plus shortest-uncached-prefill-first admission.

Eviction: generated-token blocks first (never reused), then prompt blocks by a
key fixed when they turn idle (idle time plus a bonus for blocks reused
before), skipping blocks of sessions with a request waiting in the queue.
Admission: estimate each waiting request's uncached prompt from its session's
cached prefix and admit the cheapest first, with aging against starvation.

A block's `session` is the session that computed it; prefixes shared across
sessions (system prompts) belong to whoever computed them first. So a
session's own blocks start at `first[session]`, the shallowest depth it ever
computed, and everything above that is assumed shared and hot.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


def _bucket(x, base):
    b = 0
    while b < 9 and x > base * 2 ** b:
        b += 1
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}    # idle output blocks, oldest first
        self.heap = []        # (key, seq, id, stamp) of idle prompt blocks
        self.idle = {}        # idle prompt block id -> (stamp, session)
        self.seq = 0
        self.depths = defaultdict(set)  # session -> depths of its cached prompt blocks
        self.first = {}       # session -> shallowest depth it ever computed
        self.waiting_sessions = set()
        self.aging = params.get("aging", 0.6)        # tokens of credit per ms waited
        self.predict = params.get("predict", True)
        self.default_gap = params.get("default_gap", 10000.0)
        self.gap_w = params.get("gap_w", 0.0)
        self.dead_mult = params.get("dead_mult", 1e9)  # off
        self.dead_add = params.get("dead_add", 1e9)
        self.lru = {}         # idle prompt blocks, oldest idle first
        self.idle_t = {}      # block id -> when it last turned idle
        self.bgap = {}        # block id -> smoothed idle-to-hit gap, ms
        self.sgap = {}        # session -> last idle-to-hit gap seen on its blocks
        self.n_dead = 0
        self.wait_cap = params.get("wait_cap", 1e12)
        self.est = {}
        self.pre_seen = set()
        self.run_cap = params.get("run_cap", 10)
        self.use_prev = params.get("use_prev", False)
        self.sess_req = {}    # session -> (request, prompt tokens) last seen waiting
        self.sess_prev = {}   # session -> the one before that
        self.minev = {}       # session -> shallowest own block evicted since it last computed
        self.actual = defaultdict(int)
        self.out_w = params.get("out_w", 0.0)      # prompt tokens per output block
        self.unknown_out = params.get("unknown_out", 1.0)
        self.run_hist = [0] * 9
        self.q_hist = [0] * 10
        self.req_out = defaultdict(int)   # request -> output blocks
        self.req_sess = {}
        self.sess_last_out = {}
        self.sess_prev_len = {}
        self.out_pairs = [[0] * 5 for _ in range(5)]  # prev vs next output bucket
        # diagnostics: evicted blocks that were later recomputed
        self.evicted_info = {}  # hash -> (hits, depth)
        self.ev_hits = [0] * 10
        self.re_hits = [0] * 10
        self.ev_depth = [0] * 10
        self.re_depth = [0] * 10

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output:
            r = block.request
            if r not in self.req_out and s is not None:
                self.req_sess[r] = s
                self._close_prev(s, r)
            self.req_out[r] += 1
            return
        self.actual[block.request] += 1
        if s is None:
            return
        self.minev.pop(s, None)
        self.depths[s].add(block.depth)
        f = self.first.get(s)
        if f is None or block.depth < f:
            self.first[s] = block.depth
        info = self.evicted_info.pop(block.hash, None)
        if info is not None:
            self.re_hits[min(info[0], 9)] += 1
            self.re_depth[_bucket(info[1], 8)] += 1

    def _close_prev(self, s, r):
        """A new request r of session s started producing output: bucket the
        previous request's output length against the one before it."""
        prev = self.sess_last_out.get(s)
        self.sess_last_out[s] = r
        if prev is None:
            return
        n_prev = self.req_out.get(prev, 0)
        pp = self.sess_prev_len.get(s)
        self.sess_prev_len[s] = n_prev
        if pp is not None:
            self.out_pairs[_bucket(pp, 2) // 2][_bucket(n_prev, 2) // 2] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        self.seq += 1
        bid = block.id
        self.idle_t[bid] = now
        if self.predict:
            g = self.bgap.get(bid)
            if g is None:
                g = self.sgap.get(block.session, self.default_gap)
            key = now - self.gap_w * g  # LRU, but blocks with long gaps age faster
        else:
            key = now
        self.idle[bid] = (block.stamp, block.session)
        self.lru[bid] = None
        heapq.heappush(self.heap, (key, self.seq, bid, block.stamp))

    def on_hit(self, block, now, was_idle):
        bid = block.id
        self.out_idle.pop(bid, None)
        self.idle.pop(bid, None)
        self.lru.pop(bid, None)
        if was_idle and not block.is_output:
            t = self.idle_t.get(bid)
            if t is not None:
                g = now - t
                old = self.bgap.get(bid)
                self.bgap[bid] = g if old is None else 0.5 * (old + g)
                if block.session is not None:
                    self.sgap[block.session] = g

    def on_evicted(self, block, now):
        bid = block.id
        self.out_idle.pop(bid, None)
        self.idle.pop(bid, None)
        self.lru.pop(bid, None)
        self.idle_t.pop(bid, None)
        self.bgap.pop(bid, None)
        if block.is_output:
            return
        self.ev_hits[min(block.hits, 9)] += 1
        self.ev_depth[_bucket(block.depth, 8)] += 1
        if len(self.evicted_info) < 200000:
            self.evicted_info[block.hash] = (block.hits, block.depth)
        s = block.session
        if s is not None:
            m = self.minev.get(s)
            if m is None or block.depth < m:
                self.minev[s] = block.depth
            d = self.depths.get(s)
            if d is not None:
                d.discard(block.depth)
                if not d:
                    del self.depths[s]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, idle, protected = self.heap, self.idle, self.waiting_sessions
        # blocks idle far past their predicted return: their session is likely done
        if self.predict:
            lru, idle_t, bgap, sgap = self.lru, self.idle_t, self.bgap, self.sgap
            dead = []
            for bid in lru:
                if len(victims) + len(dead) >= n:
                    break
                cur = idle[bid]
                g = bgap.get(bid)
                if g is None:
                    g = sgap.get(cur[1], self.default_gap)
                if now - idle_t[bid] < self.dead_mult * g + self.dead_add:
                    break
                dead.append(bid)
            for bid in dead:
                del idle[bid]
                del lru[bid]
                victims.append(bid)
            self.n_dead += len(dead)
        skipped = []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            cur = idle.get(bid)
            if cur is None or cur[0] != stamp:
                continue
            if cur[1] is not None and cur[1] in protected:
                skipped.append(entry)
                continue
            del idle[bid]
            self.lru.pop(bid, None)
            victims.append(bid)
        for entry in skipped:
            if len(victims) < n:
                del idle[entry[2]]
                self.lru.pop(entry[2], None)
                victims.append(entry[2])
            else:
                heapq.heappush(heap, entry)
        return victims

    # ---- queue ----
    def _cached_tokens(self, session, prompt_tokens, request):
        f = self.first.get(session)
        if f is None:
            return 0
        d = self.depths.get(session)
        k = f
        if d:
            while k in d:
                k += 1
        est = k * self.block_size
        cur = self.sess_req.get(session)
        if cur is None or cur[0] != request:
            if cur is not None:
                self.sess_prev[session] = cur
            self.sess_req[session] = (request, prompt_tokens)
        prev = self.sess_prev.get(session)
        if prev is not None and self.use_prev:
            alt = min(prev[1], self.minev.get(session, 1 << 30) * self.block_size)
            if alt > est:
                est = alt
        return min(est, prompt_tokens)

    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        self.run_hist[min(running, 32) // 4] += 1
        self.q_hist[min(len(waiting), 9)] += 1
        if running >= self.run_cap:
            return []
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        aging, cap = self.aging, self.wait_cap
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted and w.request not in self.pre_seen:
                self.pre_seen.add(w.request)
            waited = now - w.first_seen
            if waited > cap:
                keys.append((-1e12 - waited, i))
                continue
            cost = w.prompt_tokens - self._cached_tokens(w.session, w.prompt_tokens, w.request)
            if w.request not in self.est:
                self.est[w.request] = cost
            last =self.sess_last_out.get(w.session)
            out = self.req_out.get(last, 0) if last is not None else self.unknown_out
            keys.append((cost + self.out_w * out - aging * waited, i))
        keys.sort()
        return [i for _, i in keys]

    def _est_err(self):
        """Histogram of (actual - estimated) uncached prompt blocks, per request
        seen waiting: <-64, <-16, <-4, <-1, ~0, >1, >4, >16, >64."""
        h = [0] * 9
        edges = [-64, -16, -4, -1, 1, 4, 16, 64]
        for r, e in self.est.items():
            d = self.actual.get(r, 0) - e / self.block_size
            b = 0
            while b < 8 and d > edges[b]:
                b += 1
            h[b] += 1
        return h

    def stats(self):
        return {
            "dead": self.n_dead,
            "est_err": self._est_err(),
            "preempted_requests": len(self.pre_seen),
            "seen_requests": len(self.est),
            "run_hist": self.run_hist,
            "q_hist": self.q_hist,
            "out_pairs": self.out_pairs,
            "out_blocks_hist": [sum(1 for v in self.req_out.values() if _bucket(v, 2) // 2 == b) for b in range(5)],
            "ev_hits": self.ev_hits,
            "re_hits": self.re_hits,
            "ev_depth": self.ev_depth,
            "re_depth": self.re_depth,
        }
