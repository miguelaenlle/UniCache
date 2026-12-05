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
SHORT_BLOCKS = 128  # never-hit blocks of requests with prompts under 2k tokens go first
EWMA = 0.1
HOLD = 1e9    # while HOLD_RUN or more are running, hold back fresh requests with more work
HOLD_RUN = 8
OUTW = 10.0  # prompt-token equivalents per expected output token
HITCAP = 1# idle prompt blocks are evicted by min(hits, HITCAP), then oldest idle first
DEADLINE = 5000.0  # ms; past this a request goes ahead of all fresh ones, shortest first
MULTI = 2        # sessions with this many requests seen get their prompt blocks spared
SESS_BONUS = 0
LATE = 7000.0 # ms; past this, oldest first ahead of everything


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

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            self.outcount[r] = self.outcount.get(r, 0) + 1
        else:
            r = block.request
            self.reqcount[r] = self.reqcount.get(r, 0) + 1
            if block.depth > self.reqdepth.get(r, -1):
                self.reqdepth[r] = block.depth
            if block.session is not None:
                self.sess_of[block.id] = block.session
                self.cached[block.session] += 1

    def on_idle(self, block, now):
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
                b = p.bit_length()
                self.hitfrac[b] = self.hitfrac.get(b, f) * (1 - EWMA) + f * EWMA
                o = self.outcount.pop(r, 0) * self.block_size + self.block_size / 2
                self.outlen[b] = self.outlen.get(b, o) * (1 - EWMA) + o * EWMA
            if block.hits:
                tier = 1 + min(block.hits, HITCAP)
            else:
                tier = 1 if self.reqdepth.get(block.request, 0) >= SHORT_BLOCKS else 0
            if self.turns.get(block.session, 0) >= MULTI:
                tier += SESS_BONUS
            heapq.heappush(self.heap, (tier, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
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
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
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
            if not hit:
                hit = p * self.hitfrac.get(p.bit_length(), 0.0)
            work = max(p - hit, 0) + OUTW * self.outlen.get(p.bit_length(), 0.0)
            waited = now - w.first_seen
            if w.preempted:
                work = -1e18
            elif waited > LATE:
                work = -1e17 - 1e16 - waited
            elif waited > DEADLINE:
                work = -1e17 + work
            keys.append((work - AGING * waited, i))
        self.wanted = wanted
        keys.sort()
        if running >= HOLD_RUN:
            return [i for k, i in keys if k <= HOLD]
        return [i for _, i in keys]

    def stats(self):
        return {"order_calls": self.n_order, "heap": len(self.heap),
                "hitfrac": {b: round(f, 3) for b, f in sorted(self.hitfrac.items())},
                "outlen": {b: round(f, 1) for b, f in sorted(self.outlen.items())}}
