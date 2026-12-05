"""Joint policy: tiered LRU eviction plus cache-aware shortest-work-first admission.

Eviction tiers, each least recently used first:
  0  output blocks (never reused)
  1  prompt blocks of sessions that have sent only one request (a third return)
  2  everything else
Blocks of sessions with a request waiting in the queue are taken last.

Admission: preempted requests first, then by the prompt tokens the request is
expected to compute (prompt minus what its session still has cached), minus an
aging credit so long prompts are not starved.
"""
from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, age_tokens_per_s=500.0,
                 out_weight=0.0, hold_tokens=1536, hold_running=12, hold_ms=7000.0,
                 **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {}, {})   # block id -> session, insertion-ordered: oldest idle first
        self.where = {}             # block id -> tier index
        self.sess_reqs = {}         # session -> number of requests seen (capped at 2)
        self.last_req = {}          # session -> last request id that cached a block
        self.sess_cached = {}       # session -> prompt blocks in cache
        self.chain = {}             # session -> cached prefix of its latest prompt, blocks
        self.chain_req = {}         # session -> request that last extended the chain
        self.chain_ids = {}         # session -> {depth: block id} along the chain
        self.req_out = {}         # running request -> output blocks so far
        self.sess_out = {}          # session -> EWMA of output blocks per request
        self.glob_out = 4.0         # EWMA over all requests
        self.waiting_sessions = set()
        self.age = age_tokens_per_s / 1000.0
        self.out_weight = out_weight
        self.n_order = 0
        self.n_done = 0
        self.n_full = 0
        self.n_held = 0
        self.hold_tokens = hold_tokens
        self.hold_running = hold_running
        self.hold_ms = hold_ms
        self.sum_wait = 0
        self.t0 = self.t1 = None
        self.err_sess = 0.0
        self.err_glob = 0.0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if self.last_req.get(s) != block.request:
            self.sess_reqs[s] = 2 if s in self.last_req else 1
            self.last_req[s] = block.request
        r = block.request
        if block.is_output:
            self.req_out[r] = self.req_out.get(r, 0) + 1
        else:
            self.req_out.setdefault(r, 0)
            self.sess_cached[s] = self.sess_cached.get(s, 0) + 1
            ids = self.chain_ids.get(s)
            if ids is None:
                self.chain_ids[s] = ids = {}
            d = block.depth
            ids[d] = block.id
            if self.chain.get(s, 0) <= d or self.chain_req.get(s) != r:
                self.chain[s] = d + 1
                self.chain_req[s] = r

    def on_idle(self, block, now):
        s = block.session
        o = self.req_out.pop(block.request, None)
        if o is not None and s is not None:
            # the request ended: learn its session's output length
            g = self.glob_out
            p = self.sess_out.get(s)
            self.err_sess += abs(o - (g if p is None else p))
            self.err_glob += abs(o - g)
            self.n_done += 1
            self.sess_out[s] = o if p is None else 0.5 * p + 0.5 * o
            self.glob_out = 0.99 * g + 0.01 * o
        if block.is_output:
            t = 0
        else:
            t = 1 if block.hits == 0 and (s is None or self.sess_reqs.get(s, 1) < 2) else 2
        self.tiers[t][block.id] = s
        self.where[block.id] = t

    def _drop(self, block):
        t = self.where.pop(block.id, None)
        if t is not None:
            del self.tiers[t][block.id]

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_cached.get(s, 0) - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                self.sess_cached.pop(s, None)
            ids = self.chain_ids.get(s)
            d = block.depth
            if ids is not None and ids.get(d) == block.id:
                del ids[d]
                if self.chain.get(s, 0) > d:
                    self.chain[s] = d

    def select_victims(self, n, now):
        victims, deferred = [], []
        ws = self.waiting_sessions
        for tier in self.tiers:
            for bid, s in tier.items():
                if s is not None and s in ws:
                    if len(deferred) < n:
                        deferred.append(bid)
                    continue
                victims.append(bid)
                if len(victims) >= n:
                    return victims
        victims.extend(deferred[: n - len(victims)])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        if running >= 32:
            self.n_full += 1
        self.sum_wait += len(waiting)
        if self.t0 is None:
            self.t0 = now
        self.t1 = now
        bs = self.block_size
        cached = self.chain
        age = self.age
        sess_out, glob_out, ow = self.sess_out, self.glob_out, self.out_weight * bs
        # a big prefill slows every running decode; hold it back briefly when many run
        busy = running >= self.hold_running
        hold_tokens, hold_ms = self.hold_tokens, self.hold_ms
        ws = set()
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            hit = 0
            out = glob_out
            if s is not None:
                ws.add(s)
                hit = cached.get(s, 0) * bs
                out = sess_out.get(s, glob_out)
            work = w.prompt_tokens - max(w.computed_tokens, min(hit, w.prompt_tokens - 1))
            if busy and work >= hold_tokens and now - w.first_seen < hold_ms and not w.preempted:
                self.n_held += 1
                continue
            keys.append((0 if w.preempted else 1, work + ow * out - age * (now - w.first_seen), i))
        self.waiting_sessions = ws
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        return {"order_calls": self.n_order, "calls_with_32_running": self.n_full,
                "mean_waiting": round(self.sum_wait / max(1, self.n_order), 2),
                "span_s": round(((self.t1 or 0) - (self.t0 or 0)) / 1000.0, 1),
                "held": self.n_held, "sessions": len(self.sess_reqs),
                "idle_by_tier": [len(t) for t in self.tiers],
                "requests_done": self.n_done, "mean_out_blocks": round(self.glob_out, 2),
                "out_mae_session": round(self.err_sess / max(1, self.n_done), 2),
                "out_mae_global": round(self.err_glob / max(1, self.n_done), 2)}
