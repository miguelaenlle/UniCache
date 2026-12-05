"""Joint policy: eviction drops generated-token blocks first, then least recently
used prompt blocks (blocks reused by many requests get extra protection).
Admission runs the request with the least uncached prompt work first, with aging
so long prompts are not starved."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 0.0
ONESHOT_PENALTY_MS = 0.0# unreused blocks of a first-turn session go early   # protection per past hit, capped
HIT_CAP = 3
TURN_BONUS_MS = 60000.0  # protection per earlier turn of the block's session
TURN_CAP = 1
AGE_TOKENS_PER_MS = 0.5
OUT_W = 0.0
STARVE_MS = 16000.0
CACHED_W = 1.6# extra priority per cached prompt token  # past this wait a request goes first, oldest first  # weight of predicted output tokens vs uncached prompt tokens
PROTECT_WAITING = True
TURN_PRIO = 2000.0  # admission priority (tokens) per earlier turn of the session
TURN_PRIO_CAP = 5
TURN_EXP = 1  # shape of the turn term: min(turns, cap) ** TURN_EXP
PREFIX = False
PASS_TOKENS = 0  # admit at most this much estimated uncached prompt per pass (0: no cap)
RECENT_MS = 0.0  # multi-turn sessions idle less than this are evicted after others
RECENT_TURNS = 2
DEPTH_MS = 0.0  # per block of depth: deeper prompt blocks go earlier
BASE_TOKENS = 0 # aging: waiting 1 ms offsets this many tokens of work


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp
        self.seq = 0
        self.sess_cached = defaultdict(int)  # session -> cached prompt blocks
        self.blk_sess = {}
        self.waiting_sessions = set()
        self.sess_turns = defaultdict(int)
        self.sess_last_req = {}
        self.sess_last_t = {}
        self.gaps = []
        self.req_info = {}
        self.sess_idle_t = {}
        self.sess_depths = defaultdict(dict)  # session -> {depth: cached prompt blocks}
        self.blk_depth = {}
        self.contig = {}  # session -> cached prefix length in blocks (memo)
        self.preempted = set()
        self.ev_prompt = 0
        self.ev_orphan = 0

    def prefix_blocks(self, s):
        c = self.contig.get(s)
        if c is None:
            d = self.sess_depths.get(s)
            c = 0
            if d:
                while c in d:
                    c += 1
            self.contig[s] = c
        return c

    def stats(self):
        hist = defaultdict(int)
        for t in self.sess_turns.values():
            hist[min(t, 10)] += 1
        g = sorted(self.gaps)
        q = [round(g[int(len(g) * p)]) for p in (0.1, 0.25, 0.5, 0.75, 0.9)] if g else []
        agg = defaultdict(lambda: [0, 0])
        for p, o, t in self.req_info.values():
            pb = "p<32" if p < 32 else ("p<256" if p < 256 else "p>=256")
            k = pb + ("/t1" if t == 1 else "/t2+")
            agg[k][0] += 1
            agg[k][1] += o
        out = {k: [v[0], round(v[1] / v[0], 1)] for k, v in agg.items()}
        return {"sessions": len(self.sess_turns), "turn_hist": dict(hist), "gap_q": q, "out_blocks": out,
                "preempted": len(self.preempted), "ev_prompt": self.ev_prompt, "ev_orphan": self.ev_orphan}

    # ---- cache ----
    def on_cached(self, block, now):
        r = self.req_info.get(block.request)
        if r is None:
            r = self.req_info[block.request] = [0, 0, self.sess_turns.get(block.session, 0) + 1]
        r[1 if block.is_output else 0] += 1
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_cached[s] += 1
            self.blk_sess[block.id] = s
            d = self.sess_depths[s]
            d[block.depth] = d.get(block.depth, 0) + 1
            self.blk_depth[block.id] = block.depth
            self.contig.pop(s, None)
            if self.sess_last_req.get(s) != block.request:
                lt = self.sess_last_t.get(s)
                if lt is not None:
                    self.gaps.append(now - lt)
                self.sess_last_t[s] = now
                self.sess_last_req[s] = block.request
                self.sess_turns[s] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.session is not None and not block.is_output:
            self.sess_idle_t[block.session] = now
        if block.is_output:
            key = -1e18
        else:
            t = self.sess_turns.get(block.session, 1)
            key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP) + TURN_BONUS_MS * min(t - 1, TURN_CAP)
            key -= DEPTH_MS * block.depth
            if t <= 1 and block.hits == 0:
                key -= ONESHOT_PENALTY_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.blk_sess.pop(block.id, None)
        if s is not None:
            dp = self.blk_depth.pop(block.id)
            self.ev_prompt += 1
            if self.prefix_blocks(s) < dp:
                self.ev_orphan += 1
            d = self.sess_depths[s]
            if d.get(dp, 0) <= 1:
                d.pop(dp, None)
                if not d:
                    del self.sess_depths[s]
            else:
                d[dp] -= 1
            self.contig.pop(s, None)
            c = self.sess_cached[s] - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                del self.sess_cached[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, bsess, held = (self.waiting_sessions if PROTECT_WAITING else None), self.blk_sess, []
        recent, turns, sit = [], self.sess_turns, self.sess_idle_t
        cutoff = now - RECENT_MS
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                s = bsess.get(bid)
                if s is not None:
                    if protect and s in protect:
                        held.append(e)
                        continue
                    if RECENT_MS and turns.get(s, 0) >= RECENT_TURNS and sit.get(s, -1e18) > cutoff:
                        recent.append(e)
                        continue
                del idle[bid]
                victims.append(bid)
        for lst in (recent, held):
            i = 0
            while i < len(lst) and len(victims) < n:
                bid = lst[i][2]
                del idle[bid]
                victims.append(bid)
                i += 1
            for e in lst[i:]:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sc = self.sess_cached
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        for w in waiting:
            if w.preempted:
                self.preempted.add(w.request)

        ri, lr, st = self.req_info, self.sess_last_req, self.sess_turns

        def cost(i):
            w = waiting[i]
            if now - w.first_seen > STARVE_MS:
                return w.first_seen - 1e12
            if w.session is None:
                cached = 0
            elif PREFIX:
                cached = self.prefix_blocks(w.session) * bs
            else:
                cached = sc.get(w.session, 0) * bs
            work = max(w.prompt_tokens - cached, 0) + BASE_TOKENS - CACHED_W * min(cached, w.prompt_tokens)
            if OUT_W:
                r = ri.get(lr.get(w.session))
                ob = r[1] if r is not None else (0.5 if w.prompt_tokens < 32 else (14.0 if w.prompt_tokens < 256 else 20.0))
                work += OUT_W * bs * ob
            if TURN_PRIO and w.session is not None:
                work -= TURN_PRIO * min(st.get(w.session, 0), TURN_PRIO_CAP) ** TURN_EXP
            return work - AGE_TOKENS_PER_MS * (now - w.first_seen)

        ranked = sorted(range(len(waiting)), key=cost)
        if not PASS_TOKENS:
            return ranked
        out, tot = [], 0
        for i in ranked:
            w = waiting[i]
            c = sc.get(w.session, 0) * bs if w.session is not None else 0
            tot += max(w.prompt_tokens - c, 0)
            if out and tot > PASS_TOKENS:
                break
            out.append(i)
        return out
