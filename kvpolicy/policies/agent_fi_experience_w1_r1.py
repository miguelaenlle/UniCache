"""Joint policy: eviction drops generated-token blocks first, then least recently
used prompt blocks (blocks reused by many requests get extra protection).
Admission runs the request with the least uncached prompt work first, with aging
so long prompts are not starved."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 0.0
ONESHOT_PENALTY_MS = 15000.0  # unreused blocks of a first-turn session go early   # protection per past hit, capped
HIT_CAP = 3
TURN_BONUS_MS = 0.0   # protection per earlier turn of the block's session
TURN_CAP = 1
AGE_TOKENS_PER_MS = 0.2
OUT_W = 1.0
STARVE_MS = 1e18  # past this wait a request goes first, oldest first  # weight of predicted output tokens vs uncached prompt tokens
BASE_TOKENS = 0  # aging: waiting 1 ms offsets this many tokens of work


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
        return {"sessions": len(self.sess_turns), "turn_hist": dict(hist), "gap_q": q, "out_blocks": out}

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
        if block.is_output:
            key = -1e18
        else:
            t = self.sess_turns.get(block.session, 1)
            key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP) + TURN_BONUS_MS * min(t - 1, TURN_CAP)
            if t <= 1 and block.hits == 0:
                key -= ONESHOT_PENALTY_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.blk_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_cached[s] - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                del self.sess_cached[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, bsess, held = self.waiting_sessions, self.blk_sess, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if protect and bsess.get(bid) in protect:
                    held.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        while held and len(victims) < n:
            e = held.pop(0)
            del idle[e[2]]
            victims.append(e[2])
        for e in held:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sc = self.sess_cached
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}

        ri, lr = self.req_info, self.sess_last_req

        def cost(i):
            w = waiting[i]
            if now - w.first_seen > STARVE_MS:
                return w.first_seen - 1e12
            cached = sc.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0) + BASE_TOKENS
            if OUT_W:
                r = ri.get(lr.get(w.session))
                ob = r[1] if r is not None else (0.6 if w.prompt_tokens < 512 else 10.6)
                work += OUT_W * bs * ob
            return work - AGE_TOKENS_PER_MS * (now - w.first_seen)

        return sorted(range(len(waiting)), key=cost)
