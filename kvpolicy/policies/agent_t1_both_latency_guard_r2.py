"""Joint policy.

Eviction, in this order:
  1. generated-token blocks (never reused);
  2. prompt blocks stranded behind an evicted block of their session;
  3. blocks of sessions that have sent only one request so far (in this
     workload about two thirds of sessions never send a second one, while a
     session that has sent two keeps going nine times out of ten);
  4. the rest;
least recently idle first within each tier. Blocks of sessions waiting in the
queue are taken last.

Admission: least uncached prompt work first, with waiting time converted into
priority so that no request waits too long."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # idle generated-token blocks, oldest first
        self.orphans = {}      # idle prompt blocks behind a hole, oldest first
        self.young = {}        # idle prompt blocks of one-request sessions: id -> block
        self.idle = {}         # other idle prompt blocks, oldest first: id -> block
        self.sess_idle = {}    # session -> {id: block} of its idle blocks in young/idle
        self.sess_depth = {}   # session -> cached contiguous prompt depth (estimate)
        self.first_req = {}    # session -> its first request id
        self.mature = set()    # sessions seen with a second request
        self.aging_ms = params.get("aging_ms", 1e9)
        self.cap_ms = params.get("cap_ms", 5000.0)
        self.pass_tokens = params.get("pass_tokens", 4096)
        self.n_held = 0
        self.waiting_sessions = set()
        self.n_evict = [0, 0, 0, 0, 0]

    def _see(self, s, r):
        f = self.first_req.get(s)
        if f is None:
            self.first_req[s] = r
        elif f != r and s not in self.mature:
            self.mature.add(s)
            si = self.sess_idle.get(s)
            if si:
                for bid, b in si.items():
                    if self.young.pop(bid, None) is not None:
                        self.idle[bid] = b

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        self._see(s, block.request)
        if not block.is_output and block.depth + 1 > self.sess_depth.get(s, 0):
            self.sess_depth[s] = block.depth + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        s = block.session
        if s is None:
            self.idle[block.id] = block
            return
        if block.depth > self.sess_depth.get(s, 0):
            self.orphans[block.id] = None
            return
        if s in self.mature or block.hits:
            self.idle[block.id] = block
        else:
            self.young[block.id] = block
        self.sess_idle.setdefault(s, {})[block.id] = block

    def _forget(self, block):
        bid = block.id
        self.out_idle.pop(bid, None)
        self.orphans.pop(bid, None)
        if self.idle.pop(bid, None) is not None or self.young.pop(bid, None) is not None:
            si = self.sess_idle.get(block.session)
            if si is not None:
                si.pop(bid, None)
                if not si:
                    del self.sess_idle[block.session]

    def on_hit(self, block, now, was_idle):
        self._forget(block)

    def on_evicted(self, block, now):
        self._forget(block)
        s = block.session
        if block.is_output or s is None:
            return
        if block.depth < self.sess_depth.get(s, 0):
            self.sess_depth[s] = block.depth
            si = self.sess_idle.get(s)
            if si:
                d = block.depth
                for bid in [b for b, blk in si.items() if blk.depth > d]:
                    del si[bid]
                    if self.idle.pop(bid, None) is None:
                        self.young.pop(bid, None)
                    self.orphans[bid] = None

    def _take(self, pool, need, protect, v, skipped):
        for bid, b in pool.items():
            if b.session in protect:
                skipped.append(bid)
                continue
            v.append(bid)
            need -= 1
            if need == 0:
                break
        return need

    def select_victims(self, n, now):
        v = list(islice(self.out_idle, n))
        cnt = self.n_evict
        cnt[0] += len(v)
        need = n - len(v)
        if need > 0 and self.orphans:
            o = list(islice(self.orphans, need))
            cnt[1] += len(o)
            v.extend(o)
            need -= len(o)
        if need > 0:
            protect = self.waiting_sessions
            skipped = []
            k = len(v)
            need = self._take(self.young, need, protect, v, skipped)
            cnt[2] += len(v) - k
            if need:
                k = len(v)
                need = self._take(self.idle, need, protect, v, skipped)
                cnt[3] += len(v) - k
            if need:
                v.extend(skipped[:need])
                cnt[4] += min(need, len(skipped))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        ws = set()
        for w in waiting:
            s = w.session
            if s is not None:
                ws.add(s)
                self._see(s, w.request)
        self.waiting_sessions = ws
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sd = self.sess_depth
        rate = 8192.0 / self.aging_ms
        cap = self.cap_ms
        keys = []
        for i, w in enumerate(waiting):
            wait = now - w.first_seen
            if wait > cap:
                keys.append((-1e12 - wait, i))  # overdue: oldest first, ahead of all
                continue
            cached = sd.get(w.session, 0) * bs if w.session is not None else 0
            work = w.prompt_tokens - max(cached, w.computed_tokens)
            if work < 0:
                work = 0
            keys.append((work - wait * rate, i))
        keys.sort()
        # admit at most about pass_tokens of new prefill per pass, so that the
        # running requests' decode passes stay short; overdue requests always go
        budget = self.pass_tokens
        out = []
        for k, i in keys:
            if k < -1e11:
                out.append(i)
                continue
            if out and budget <= 0:
                self.n_held += 1
                break
            out.append(i)
            budget -= k + 0.0
        return out

    def stats(self):
        return {"evict_out_orphan_young_old_protected": self.n_evict,
                "sessions": len(self.first_req), "mature": len(self.mature)}
