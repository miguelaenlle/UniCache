"""Joint policy: session-aware eviction + shortest-remaining-prefill admission.

Eviction: generated-token blocks first (never reused), then prompt blocks in
LRU order (a request's tail before its head), but blocks of sessions that
have a request waiting in the queue are kept until nothing else is left.

Admission: order waiting requests by estimated uncached prompt tokens (the
session's cached prefix is credited), with aging so long prompts are not
starved.
"""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp of live heap entry
        self.blocks = {}        # id -> Block (cached)
        self.seq = 0
        self.sess_cached = {}   # session -> max cached prompt depth + 1 (approx)
        self.waiting_sess = set()
        self.age_ms = float(params.get("age_ms", 60000.0))
        self.hit_ms = float(params.get("hit_ms", 0.0))
        self.total_w = float(params.get("total_w", 0.0))
        self.c0 = float(params.get("c0", 4000.0))
        self.prefill_cap = float(params.get("prefill_cap", 0.0))
        self.protect_k = int(params.get("protect_k", 8))
        self.n_calls = 0
        self.deferred = 0
        self.st = Counter()
        self.sess_reqs = {}
        self.out_count = {}     # running request -> output blocks so far
        self.req_depth = {}
        self.pre_ids = set()
        self.sess_rank = {}
        self.sess_out = {}      # session -> EMA of output blocks per request
        self.sess_last = {}     # session -> last output blocks
        self.g_sum = 0.0
        self.g_n = 0

    def finish_output(self, sess, n):
        st = self.st
        st["outs"] += 1
        self.g_sum += n
        self.g_n += 1
        gm = self.g_sum / self.g_n
        if sess is None:
            return
        last = self.sess_last.get(sess)
        if last is not None:
            st["pairs"] += 1
            st["err_prev"] += abs(n - last)
            st["err_ema"] += abs(n - self.sess_out[sess])
            st["err_glob"] += abs(n - gm)
            self.sess_out[sess] = 0.5 * self.sess_out[sess] + 0.5 * n
        else:
            self.sess_out[sess] = n
        self.sess_last[sess] = n
        h = "out<4" if n < 4 else "out<16" if n < 16 else "out<64" if n < 64 else "out>=64"
        st[h] += 1
    # ---- cache ----
    def on_cached(self, block, now):
        self.blocks[block.id] = block
        st = self.st
        st["cached_out" if block.is_output else ("cached_nosess" if block.session is None else "cached_sess")] += 1
        if block.is_output:
            self.out_count[block.request] = self.out_count.get(block.request, 0) + 1
        elif block.depth + 1 > self.req_depth.get(block.request, 0):
            self.req_depth[block.request] = block.depth + 1
        if block.depth == 0:
            st["reqs"] += 1
            if block.session is not None:
                self.sess_reqs[block.session] = self.sess_reqs.get(block.session, 0) + 1
        if not block.is_output and block.session is not None:
            d = self.sess_cached.get(block.session, 0)
            if block.depth + 1 > d:
                self.sess_cached[block.session] = block.depth + 1

    def on_idle(self, block, now):
        if block.is_output:
            r = block.request
            n = self.out_count.pop(r, None)
            if n is not None:
                self.finish_output(block.session, n)
                pd = self.req_depth.pop(r, 0)
                b = "pl<32" if pd < 32 else "pl<128" if pd < 128 else "pl<512" if pd < 512 else "pl>=512"
                self.st[b + "_n"] += 1
                self.st[b + "_out"] += n
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            item = (0, 0.0, self.seq, block.id, block.stamp)
        else:
            h = block.hits
            item = (1, now + self.hit_ms * (math.log2(1 + h) if h else 0.0),
                    self.seq, block.id, block.stamp)
        heapq.heappush(self.heap, item)

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        st = self.st
        st["hit_nosess" if block.session is None else "hit_sess"] += 1
        if block.hits == 1:
            st["first_hit"] += 1
        if was_idle and block.idle_since is not None:
            g = now - block.idle_since
            k = "gap<1s" if g < 1000 else "gap<10s" if g < 10000 else "gap<60s" if g < 60000 else "gap<300s" if g < 300000 else "gap>=300s"
            st[k] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.blocks.pop(block.id, None)
        if not block.is_output and block.session is not None:
            d = self.sess_cached.get(block.session, 0)
            if block.depth < d:
                # prefix broken at this depth
                if block.depth == 0:
                    self.sess_cached.pop(block.session, None)
                else:
                    self.sess_cached[block.session] = block.depth

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect = self.waiting_sess
        held = []
        while heap and len(victims) < n:
            item = heapq.heappop(heap)
            bid, stamp = item[3], item[4]
            if idle.get(bid) != stamp:
                continue
            b = self.blocks.get(bid)
            if item[0] == 1 and b is not None and b.session in protect:
                held.append(item)
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n:
            self.st["protect_broken"] += 1
            rank = self.sess_rank
            held.sort(key=lambda it: (-rank.get(self.blocks[it[3]].session, 0), it))
            i = 0
            while i < len(held) and len(victims) < n:
                bid = held[i][3]
                del idle[bid]
                victims.append(bid)
                i += 1
            held = held[i:]
        self.deferred += len(held)
        for item in held:
            heapq.heappush(heap, item)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_calls += 1
        st = self.st
        st["run_sum"] += running
        st["idle_sum"] += len(self.idle)
        st["cached_sum"] += len(self.blocks)
        st["wait_sum"] += len(waiting)
        for w in waiting:
            if w.preempted:
                st["preempted_seen"] += 1
                self.pre_ids.add(w.request)
        st["preempted_unique"] = len(self.pre_ids)
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sc = self.sess_cached
        age = self.age_ms
        tw = self.total_w
        c0 = self.c0

        def key(i):
            w = waiting[i]
            cached = sc.get(w.session, 0) * bs if w.session is not None else 0
            rem = max(w.prompt_tokens - min(cached, w.prompt_tokens), 1)
            return (rem + tw * w.prompt_tokens + c0) /(1.0 + (now - w.first_seen) / age)

        ordered = sorted(range(len(waiting)), key=key)
        self.sess_rank = {waiting[i].session: r for r, i in enumerate(ordered)}
        k = self.protect_k
        if k > 0:
            self.waiting_sess = {waiting[i].session for i in ordered[:k]}
        cap = self.prefill_cap
        if cap <= 0:
            return ordered
        out, tot = [], 0
        for i in ordered:
            w = waiting[i]
            cached = sc.get(w.session, 0) * bs if w.session is not None else 0
            rem = max(w.prompt_tokens - min(cached, w.prompt_tokens), 1)
            if out and tot + rem > cap:
                break
            out.append(i)
            tot += rem
        return out

    def stats(self):
        d = dict(self.st)
        d.update({"calls": self.n_calls, "deferred": self.deferred,
                  "sessions": len(self.sess_reqs),
                  "reqs_per_session_hist": dict(Counter(min(v, 30) for v in self.sess_reqs.values()))})
        return d
