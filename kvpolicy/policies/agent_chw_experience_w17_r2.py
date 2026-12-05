"""Joint policy: cache-aware shortest-job-first admission with aging, and
eviction that spares blocks of sessions with a request waiting.

Eviction order: generated-token blocks first (never reused), then prompt
blocks of sessions nothing in the queue needs (oldest idle first), then
prompt blocks of sessions that have a waiting request.

Admission: estimated work = prompt tokens not covered by the session's
cached prompt blocks; requests are ordered by that work minus a credit for
time spent waiting, so long prompts are delayed but never starved."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGING = 0.0
SHORT_BLOCKS = 0 # never-hit blocks of requests with prompts under 2k tokens go first
EWMA = 0.1
HOLD = 4000 # while HOLD_RUN or more are running, hold back fresh requests with more work
HOLD_RUN = 99
OUTW = 20.0  # prompt-token equivalents per expected output token
GHOST = 0# tier bonus for blocks whose prefix was evicted before and came back
GHOST_MAX = 40000  # evicted hashes remembered
HITCAP = 0# idle prompt blocks are evicted by min(hits, HITCAP), then oldest idle first
DEADLINE = 1e9  # ms; past this a request goes ahead of all fresh ones, shortest first
MULTI = 2      # sessions with this many requests seen get their prompt blocks spared
SESS_BONUS = 0
HITMS = 120000.0  # ms of extra idle life per hit
HITMAX = 8
NOHIT_MS = 0.0  # ms of idle life lost by never-hit blocks of single-turn sessions
SESSMS = 300000.0
GHOST_WIN = 900000.0  # ms; a prefix must come back this soon after eviction to earn GHOSTMS
GHOSTMS = 200000.0  # ms of extra idle life for blocks recomputed after their prefix was evicted  # ms of extra idle life for blocks of multi-turn sessions
LATE = 50000.0
DEPTH_MS = 20.0
GHOST_REQ = False  # a request that recomputes an evicted block gets the ghost bonus on its later blocks  # ms of idle life lost per block of depth (deep blocks go first)
SPARE_WANTED = False# evict blocks of sessions with a waiting request last
SESS_W = 0.7  # weight of the session's own output history in the estimate
SESS_EWMA = 0.5
SKIP = False  # order fresh requests that fit in unheld blocks first
SKIP_MARGIN = 0    # blocks kept back when estimating what fits # ms; past this, oldest first ahead of everything


def _bucket(p):
    """Prompt length bucket: one per doubling (four per doubling was worse)."""
    n = p.bit_length()
    return 2 * n + ((p >> (n - 2)) & 1) if n >= 2 else n


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}       # idle output blocks, oldest first
        self.idle = {}           # idle prompt blocks, oldest first
        self.sess_of = {}        # block id -> session (prompt blocks)
        self.cached = defaultdict(int)  # session -> cached prompt blocks
        self.wanted = set()      # sessions with a waiting request
        self.heap = []           # (capped hits, idle seq, id, stamp) of idle prompt blocks
        self.seq = 0
        self.n_order = 0
        self.n_hit_sess = 0
        self.reqdepth = {}       # request -> deepest prompt block it computed
        self.reqcount = {}       # request -> prompt blocks it computed
        self.ptoks = {}          # request -> prompt tokens, until its hit share is measured
        self.measured = set()
        self.outcount = {}       # request -> output blocks it cached
        self.outlen = {}         # prompt length bit_length -> EWMA output tokens
        self.hitfrac = {}        # prompt length bit_length -> EWMA share of prompt found cached
        self.turns = {}          # session -> requests seen in the queue
        self.lastreq = {}        # session -> last request seen
        self.sess_out = {}       # session -> EWMA output tokens of its earlier requests
        self.held = 0            # cached blocks a running request holds
        self.n_skip = 0
        self.ghost = {}          # hash of evicted prompt blocks, oldest first
        self.revived = set()     # ids of blocks recomputed after their prefix was evicted
        self.n_revived = 0
        self.rev_req = set()     # requests that recomputed an evicted prefix
        self.st_age, self.st_hits, self.st_dep, self.st_multi = {}, {}, {}, {}
        self.ev_age, self.ev_hits, self.ev_dep = {}, {}, {}
        self.pre_seen, self.n_pre = set(), 0

    # ---- cache ----
    def on_cached(self, block, now):
        self.held += 1
        if block.is_output:
            r = block.request
            self.outcount[r] = self.outcount.get(r, 0) + 1
        else:
            r = block.request
            self.reqcount[r] = self.reqcount.get(r, 0) + 1
            if block.depth > self.reqdepth.get(r, -1):
                self.reqdepth[r] = block.depth
            ev = self.ghost.pop(block.hash, None)
            if ev is not None and now - ev < GHOST_WIN:
                self.revived.add(block.id)
                self.n_revived += 1
                if GHOST_REQ:
                    self.rev_req.add(r)
            elif r in self.rev_req:
                self.revived.add(block.id)
            if block.session is not None:
                s = block.session
                if self.lastreq.get(s) != r:
                    self.lastreq[s] = r
                    self.turns[s] = self.turns.get(s, 0) + 1
                self.sess_of[block.id] = block.session
                self.cached[block.session] += 1

    def on_idle(self, block, now):
        self.held -= 1
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.seq += 1
            self.idle[block.id] = block.stamp
            r = block.request
            p = self.ptoks.pop(r, None)
            if p:
                # first idle block of r: all its prompt is computed, so the
                # blocks it did not compute itself were cache hits
                self.measured.add(r)
                f = max(0.0, 1.0 - self.reqcount.pop(r, 0) * self.block_size / p)
                b = _bucket(p)
                self.hitfrac[b] = self.hitfrac.get(b, f) * (1 - EWMA) + f * EWMA
                o = self.outcount.pop(r, 0) * self.block_size + self.block_size / 2
                self.outlen[b] = self.outlen.get(b, o) * (1 - EWMA) + o * EWMA
                s = block.session
                if s is not None:
                    q = self.sess_out.get(s)
                    self.sess_out[s] = o if q is None else q * (1 - SESS_EWMA) + o * SESS_EWMA
            if block.hits:
                tier = 1 + min(block.hits, HITCAP)
            else:
                tier = 1 if self.reqdepth.get(block.request, 0) >= SHORT_BLOCKS else 0
            if block.id in self.revived:
                tier += GHOST
            if self.turns.get(block.session, 0) >= MULTI:
                tier += SESS_BONUS
            # idle time plus a soft bonus per hit; seq breaks ties (tail before head)
            t = now + HITMS * min(block.hits.bit_length(), HITMAX) + self.seq * 1e-9
            if self.turns.get(block.session, 0) >= MULTI:
                t += SESSMS
            elif not block.hits:
                t -= NOHIT_MS
            t -= DEPTH_MS * block.depth
            if block.id in self.revived:
                t += GHOSTMS
            heapq.heappush(self.heap, (tier, t, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.held += 1
            a = int(now - block.idle_since).bit_length() // 2
            self.st_age[a] = self.st_age.get(a, 0) + 1
        h = min(block.hits - 1, 4)
        self.st_hits[h] = self.st_hits.get(h, 0) + 1
        d = block.depth.bit_length()
        self.st_dep[d] = self.st_dep.get(d, 0) + 1
        m = self.turns.get(block.session, 0) >= MULTI
        self.st_multi[m] = self.st_multi.get(m, 0) + 1
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output:
            a = int(now - block.idle_since).bit_length() // 2
            self.ev_age[a] = self.ev_age.get(a, 0) + 1
            h = min(block.hits, 4)
            self.ev_hits[h] = self.ev_hits.get(h, 0) + 1
            d = block.depth.bit_length()
            self.ev_dep[d] = self.ev_dep.get(d, 0) + 1
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output:
            self.revived.discard(block.id)
            g = self.ghost
            g[block.hash] = now
            if len(g) > GHOST_MAX:
                del g[next(iter(g))]
        s = self.sess_of.pop(block.id, None)
        if s is not None:
            c = self.cached[s] - 1
            if c > 0:
                self.cached[s] = c
            else:
                del self.cached[s]

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        heap, idle = self.heap, self.idle
        wanted, sess_of, spared = self.wanted, self.sess_of, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) == e[3]:
                if SPARE_WANTED and sess_of.get(bid) in wanted:
                    spared.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        for e in spared:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        cached, bs = self.cached, self.block_size
        wanted = set()
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            hit = 0
            if s is not None:
                wanted.add(s)
                if self.lastreq.get(s) != w.request:
                    self.lastreq[s] = w.request
                    self.turns[s] = self.turns.get(s, 0) + 1
                hit = cached.get(s, 0) * bs
            p = w.prompt_tokens
            if w.request not in self.measured:
                self.ptoks[w.request] = p
            b = _bucket(p)
            if not hit:
                hit = p * self.hitfrac.get(b, 0.0)
            out = self.outlen.get(b, 0.0)
            so = self.sess_out.get(s)
            if so is not None:
                out = SESS_W * so + (1 - SESS_W) * out
            work = max(p - hit, 0) + OUTW * out
            waited = now - w.first_seen
            if w.preempted:
                if w.request not in self.pre_seen:
                    self.pre_seen.add(w.request)
                    self.n_pre += 1
                work = -1e18
            elif waited > LATE:
                work = -1e17 - 1e16 - waited
            elif waited > DEADLINE:
                work = -1e17 + work
            keys.append((work - AGING * waited, i))
        self.wanted = wanted
        keys.sort()
        if running >= HOLD_RUN:
            keys = [(k, i) for k, i in keys if k <= HOLD]
        if not SKIP:
            return [i for _, i in keys]
        # skip ahead: fresh requests that would not fit in the blocks not held
        # by running requests go after those that would
        avail = self.capacity_blocks - self.held - SKIP_MARGIN
        first, later = [], []
        for k, i in keys:
            need = -(-waiting[i].prompt_tokens // bs)
            if k < -1e16 or need <= avail:
                first.append(i)
                avail -= need
            else:
                later.append(i)
        if later and first:
            self.n_skip += 1
        return first + later

    def stats(self):
        return {"hit_age": sorted(self.st_age.items()), "hit_prior": sorted(self.st_hits.items()),
                "hit_depth": sorted(self.st_dep.items()), "hit_multi": sorted(self.st_multi.items()),
                "ev_age": sorted(self.ev_age.items()), "ev_hits": sorted(self.ev_hits.items()),
                "ev_depth": sorted(self.ev_dep.items()),
                "preempted": self.n_pre, "order_calls": self.n_order, "heap": len(self.heap),
                "skips": self.n_skip, "held": self.held, "revived": self.n_revived,
                "hitfrac": {b: round(f, 3) for b, f in sorted(self.hitfrac.items())},
                "outlen": {b: round(f, 1) for b, f in sorted(self.outlen.items())}}
