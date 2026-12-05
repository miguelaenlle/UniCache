"""Joint policy: output blocks evicted first, then LRU prompt blocks, sparing
sessions with a request waiting; admission is shortest-estimated-work first
(prompt tokens minus what the session likely has cached), with aging."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 2.0
HRRN = False  # rank by (wait + overhead) / (work + base) instead
HRRN_OVERHEAD_MS = 2000.0
HRRN_BASE = 500.0
SHARED_HITS = 10 ** 9  # prompt blocks hit this often are evicted after other prompt blocks
ONE_SHOT_FIRST = False
OUT_WEIGHT = 1.0  # cost of one expected output token, in prompt tokens
HELD_FRAC = None # if set, cap by cache held by running requests instead of RUN_CAP
RUN_CAP = 15  # with this many running, hold back requests with more uncached work
BIG_WORK = 2048   # than this many tokens
HOLD_MAX_MS = 40000.0  # never hold a request back once it has waited this long


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # output blocks, oldest idle first
        self.idle = {}       # prompt blocks, oldest idle first
        self.sess = {}       # id -> session of idle prompt blocks
        self.cached = {}     # session -> cached prompt blocks (any state)
        self.blk_sess = {}   # id -> session for cached prompt blocks
        self.waiting_sess = set()
        self.shared = set()  # idle prompt blocks with many hits
        self.seen = set()    # request ids shown to order
        self.nreq = {}       # session -> requests seen
        self.out_req = {}    # request -> output blocks so far
        self.out_sess = {}   # session -> output blocks of its latest request
        self.in_cache = 0    # blocks currently cached
        self.out_total = 0
        self.out_reqs = 0

    # ---- cache ----
    def on_cached(self, block, now):
        self.in_cache += 1
        if block.is_output:
            r = block.request
            self.out_req[r] = self.out_req.get(r, 0) + 1
            if block.session is not None:
                self.out_sess[block.session] = self.out_req[r]
            self.out_total += 1
            if self.out_req[r] == 1:
                self.out_reqs += 1
        if not block.is_output and block.session is not None:
            self.blk_sess[block.id] = block.session
            self.cached[block.session] = self.cached.get(block.session, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = block.session
            if block.hits >= SHARED_HITS:
                self.shared.add(block.id)

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.shared.discard(block.id)

    def on_evicted(self, block, now):
        self.in_cache -= 1
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.shared.discard(block.id)
        s =self.blk_sess.pop(block.id, None)
        if s is not None:
            c = self.cached.get(s, 0) - 1
            if c > 0:
                self.cached[s] = c
            else:
                self.cached.pop(s, None)

    def select_victims(self, n, now):
        out = list(islice(self.idle_out, n))
        if len(out) >= n:
            return out
        ws, shared = self.waiting_sess, self.shared
        nreq = self.nreq
        spared, kept, multi = [], [], []
        for bid, s in self.idle.items():
            if s is not None and s in ws:
                spared.append(bid)
                continue
            if bid in shared:
                kept.append(bid)
                continue
            if ONE_SHOT_FIRST and nreq.get(s, 0) > 1:
                multi.append(bid)
                continue
            out.append(bid)
            if len(out) >= n:
                return out
        for bid in multi + kept + spared:
            out.append(bid)
            if len(out) >= n:
                break
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        cached = self.cached
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        seen, nreq = self.seen, self.nreq
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                nreq[w.session] = nreq.get(w.session, 0) + 1

        out_sess = self.out_sess
        mean_out = self.out_total / self.out_reqs if self.out_reqs else 0.0

        keyed = []
        for i, w in enumerate(waiting):
            c = cached.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - c, 0) - w.computed_tokens
            est = work + OUT_WEIGHT * bs * out_sess.get(w.session, mean_out)
            if HRRN:
                k = -(now - w.first_seen + HRRN_OVERHEAD_MS) / (est + HRRN_BASE)
            else:
                k = est - AGE_TOKENS_PER_MS * (now - w.first_seen)
            keyed.append((k, i, work))
        keyed.sort()
        if HELD_FRAC is None:
            if running < RUN_CAP:
                return [i for _, i, _ in keyed]
            # batch is busy: admit only cheap (mostly cached) requests
            return [i for _, i, work in keyed
                if work <= BIG_WORK or now - waiting[i].first_seen > HOLD_MAX_MS]
        # admit big uncached requests only while running requests hold little cache
        held = self.in_cache - len(self.idle) - len(self.idle_out)
        limit = HELD_FRAC * self.capacity_blocks
        res = []
        for _, i, work in keyed:
            need = waiting[i].prompt_tokens // bs + 1
            if work > BIG_WORK and held + need > limit:
                continue
            held += need
            res.append(i)
        return res

    def stats(self):
        return {"mean_out_blocks": self.out_total / self.out_reqs if self.out_reqs else 0,
                "sessions": len(self.nreq), "requests": len(self.seen)}
