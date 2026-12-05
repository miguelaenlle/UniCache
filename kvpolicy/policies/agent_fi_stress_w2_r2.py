"""Joint policy.

Eviction: output blocks first; then prompt blocks made useless by an earlier
eviction in their session; then least recently used, sparing sessions that
have a request waiting in the queue.
Admission: least estimated uncached prompt work first, with aging."""
import statistics
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_TOK_PER_MS = 0.15  # waiting 1 ms offsets this many tokens of uncached prompt
INF = 1 << 30
CACHED_BONUS = 1.0# cached tokens count against work: admit cache hits early
HRRN = False    # highest response ratio next instead of linear aging
HRRN_C = 100.0  # ms of fixed service per request
HOT_HITS = INF  # hot tier: hurt badly (21.8 s)
USE_CUT = False  # dead-block tier: hurt badly (21.0 s vs 12.4 s)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.dead = {}       # idle prompt blocks past a session's cut
        self.hot = {}        # idle prompt blocks reused HOT_HITS+ times
        self.idle = {}       # other idle prompt blocks, oldest first: id -> block
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.sess_idle = defaultdict(dict)   # session -> idle prompt blocks
        self.cut = {}        # session -> shallowest evicted prompt depth
        self.where = {}      # block id -> session
        self.waiting_sessions = set()
        self.calls = 0
        self.n_dead = 0
        self.last_req, self.last_idle, self.gaps = {}, {}, []

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            if s in self.last_idle:
                self.gaps.append(now - self.last_idle[s])
            self.last_req[s] = block.request
        if not block.is_output and s is not None:
            self.sess_blocks[s] += 1
            self.where[block.id] = s
            if block.depth <= self.cut.get(s, INF):
                self.cut.pop(s, None)  # the gap is being recomputed

    def on_idle(self, block, now):
        if block.session is not None:
            self.last_idle[block.session] = now
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = block.session
        if s is not None and block.depth > self.cut.get(s, INF):
            self.dead[block.id] = None
        elif block.hits >= HOT_HITS:
            self.hot[block.id] = None
        else:
            self.idle[block.id] = None
        if s is not None:
            self.sess_idle[s][block.id] = block.depth

    def _drop(self, block):
        bid = block.id
        self.idle_out.pop(bid, None)
        self.dead.pop(bid, None)
        self.idle.pop(bid, None)
        self.hot.pop(bid, None)
        s = block.session
        if s is not None:
            d = self.sess_idle.get(s)
            if d is not None:
                d.pop(bid, None)
                if not d:
                    del self.sess_idle[s]

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)
        s = self.where.pop(block.id, None)
        if s is None:
            return
        c = self.sess_blocks[s] - 1
        if c > 0:
            self.sess_blocks[s] = c
        else:
            del self.sess_blocks[s]
            self.cut.pop(s, None)
            return
        if USE_CUT and block.depth < self.cut.get(s, INF):
            cut = self.cut[s] = block.depth
            for bid, depth in self.sess_idle.get(s, {}).items():
                if depth > cut and bid in self.idle:
                    del self.idle[bid]
                    self.dead[bid] = None
                    self.n_dead += 1

    def select_victims(self, n, now):
        out = []
        for d in (self.idle_out, self.dead):
            for bid in d:
                if len(out) >= n:
                    return out
                out.append(bid)
        # spare prompt blocks of sessions with a request in the queue
        ws, where, held = self.waiting_sessions, self.where, []
        for d in (self.idle, self.hot):
            for bid in d:
                if len(out) >= n:
                    return out
                if where.get(bid) in ws:
                    held.append(bid)
                else:
                    out.append(bid)
        for bid in held:
            if len(out) >= n:
                break
            out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs, sb, cut = self.block_size, self.sess_blocks, self.cut
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = 0
            if s is not None:
                cached = min(sb.get(s, 0), cut.get(s, INF), w.prompt_tokens // bs) * bs
            work = w.prompt_tokens - cached - CACHED_BONUS * cached
            if HRRN:
                svc = work * 0.1 + HRRN_C
                keys.append((-(now - w.first_seen + svc) / svc, i))
            else:
                keys.append((work - AGE_TOK_PER_MS * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "sessions_cached": len(self.sess_blocks),
                "dead_marked": self.n_dead, "cut_sessions": len(self.cut),
                "gap_ms_quantiles": [round(q) for q in statistics.quantiles(self.gaps, n=10)]
                if len(self.gaps) > 10 else self.gaps,
                "n_gaps": len(self.gaps), "n_sessions": len(self.last_req)}
