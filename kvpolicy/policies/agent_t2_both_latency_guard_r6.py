"""Joint policy: class-aware eviction, cache-aware shortest-job-first admission with aging.

Eviction: generated-token blocks first (never reused), then prompt blocks of
sessions that have shown only one request and were never hit (most sessions are
single-turn), then everything else; least recently idle within a class.

Admission: estimated uncached prefill tokens (prompt minus the session's cached
prompt blocks), discounted by time waited so nobody starves.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = defaultdict(set)    # session -> request ids seen
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.n_classes = [0, 0, 0, 0, 0]
        # ms of extra residency granted by class: output, 1-request session,
        # 2-request session, longer session, shared/hit block
        self.protect = params.get("protect", [0, 0, 600000, 1e9, 1e9])
        self.req_out = defaultdict(int)      # request -> output blocks cached
        self.sess_out = {}                   # session -> [sum output blocks, finished requests]
        self.done = set()
        self.first_len = {}
        self.n_preempt = 0
        self.run_hist = [0] * 9
        self.first_out = params.get("first_out", 0.35)  # output guess for a session's first request, x global mean
        self.short_first = params.get("short_first", 256)
        self.returned = set()
        self.waiting_sessions = set()
        self.pred_err = [0.0, 0.0, 0]
        self.glob_out = [0, 0]
        self.prefill_ms = params.get("prefill_ms", 0.1)   # per uncached prompt token
        self.decode_ms = params.get("decode_ms", 22.0)    # per output token
        self.age_w = params.get("age_w", 2.0)             # ms of estimate per ms waited

    # ---- cache ----
    def _cls(self, block):
        if block.is_output:
            return 0
        s = block.session
        if block.hits == 0 and s is not None:
            n = len(self.sess_reqs[s])
            if n <= 1:
                # sessions that open with a short prompt usually come back
                return 1 if self.first_len.get(s, 1e9) >= self.short_first else 2
            if n == 2:
                return 2
            return 3
        return 4

    def _key(self, block, now):
        c = self._cls(block)
        self.n_classes[c] += 1
        return (0 if c == 0 else 1, now + self.protect[c])

    def on_cached(self, block, now):
        if block.is_output:
            self.req_out[block.request] += 1
        if block.session is not None:
            self.sess_reqs[block.session].add(block.request)
            if not block.is_output:
                self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        r = block.request
        if r not in self.done:
            self.done.add(r)
            k = self.req_out.pop(r, 0)
            g = self.glob_out
            g[0] += k
            g[1] += 1
            s = block.session
            if s is not None:
                so = self.sess_out.get(s)
                if so is None:
                    self.sess_out[s] = [k, 1]
                else:
                    if so[1] >= 1:
                        self.pred_err[0] += abs(k - so[0] / so[1])
                        self.pred_err[1] += abs(k - g[0] / g[1])
                        self.pred_err[2] += 1
                    so[0] += k
                    so[1] += 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self._key(block, now), self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.session is not None and not block.is_output:
            self.sess_blocks[block.session] -= 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        hold, deferred = self.waiting_sessions, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if e[4] in hold:
                    deferred.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        for e in deferred:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        pf, dc, aw = self.prefill_ms, self.decode_ms, self.age_w
        g = self.glob_out
        gmean = g[0] / g[1] if g[1] else 8.0
        keys = []
        self.run_hist[min(running, 32) // 4] += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        for i, w in enumerate(waiting):
            if w.preempted:
                self.n_preempt += 1
                keys.append((-1e18, i))
                continue
            cached = 0
            out = gmean * self.first_out
            s = w.session
            if s is not None:
                rs = self.sess_reqs[s]
                if w.request not in rs:
                    if s not in self.first_len:
                        self.first_len[s] = w.prompt_tokens
                    elif len(rs) == 1:
                        self.returned.add(s)
                    rs.add(w.request)
                cached = self.sess_blocks.get(s, 0) * bs
                so = self.sess_out.get(s)
                if so is not None:
                    out = (so[0] + gmean) / (so[1] + 1)
            miss = w.prompt_tokens - min(cached, w.prompt_tokens)
            keys.append((miss * pf + out * bs * dc - aw * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        e = self.pred_err
        n = e[2] or 1
        b = defaultdict(lambda: [0, 0])
        for s, L in self.first_len.items():
            k = min(int(L).bit_length(), 16)
            b[k][0] += 1
            b[k][1] += s in self.returned
        return {"preempt_seen": self.n_preempt, "running_when_waiting": self.run_hist, "ret_by_log2len": sorted(b.items()), "idle_by_class": self.n_classes, "out_blocks_mean": self.glob_out[0] / (self.glob_out[1] or 1),
                "err_session": e[0] / n, "err_global": e[1] / n, "n_pred": e[2]}
