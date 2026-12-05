"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks
never reused of sessions with a single request so far, then the remaining
prompt blocks, each in LRU order. Blocks of sessions that have a request
waiting in the queue (those are about to be reused) are skipped until
nothing else is left.

Admission: shortest estimated prefill first (prompt minus what the session
has cached), with an age cap: requests waiting longer than AGE_CAP_MS, and
preempted ones, go first in arrival order to bound the tail.
"""
import heapq
from collections import defaultdict, deque

from kvpolicy.api import Policy as Base

HEAP = False        # prompt blocks: evict smallest idle_time + HIT_W*min(hits,HIT_CAP) - DEPTH_W*depth
HIT_W = 0.0
HIT_CAP = 4
DEPTH_W = 100.0
PROTECT = True
CACHE_DISC = False
AGE_CAP_MS = 1_200_000.0   # absolute ceiling on the relative cap below (guards a runaway)
CAP_FRAC = 0.95           # cap = CAP_FRAC x running max of the estimated FCFS wait
CAP_FLOOR_MS = 60_000.0
RATE_WINDOW_MS = 300_000.0 # window for the admission rate
REQ_WORK = 1000            # per-request work (decode) added to prompt tokens
AGED_WINDOW_MS = 300_000.0
SHORT_BLOCKS = 32        # never-hit prompt blocks of requests shorter than this go first
MID_TIER = True            # then never-hit blocks of long prompts, before hit ones
COLD_TIER = False        # evict never-reused blocks of one-request sessions first
OUT_WEIGHT = 1.0        # weight of the learned output length in the cost (0 was best)
OUT_PRIOR_BLOCKS = 60.0   # prior mean output length (blocks) before any request finishes  # aged requests: arrival window first, then cost


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.idle_cold = {}  # idle prompt blocks never reused, one-request sessions
        self.idle_mid = {}   # idle prompt blocks never reused, long prompts
        self.idle = {}       # other idle prompt blocks -> session, oldest first
        self.heap = []       # HEAP mode: (key, seq, id, stamp, session)
        self.hidle = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # cached prompt blocks per session
        self.sess_req = {}   # session -> first request seen
        self.multi = set()   # sessions with more than one request
        self.waiting_sess = set()
        self.out_blocks = defaultdict(int)
        self.req_prompt = {}
        self.out_sum = defaultdict(int)  # finished requests' output blocks, by prompt-length bucket
        self.out_cnt = defaultdict(int)
        self.aged = 0
        self.req_depth = {}  # request -> deepest prompt block cached
        self.protected_evicted = 0
        self.prev_waiting = {}
        self.ad_work = 0
        self.admits = deque()  # admission times within RATE_WINDOW_MS
        self.t0 = None
        self.wmax = 0.0
        self.cap = CAP_FLOOR_MS

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] += 1
        elif block.depth >= self.req_depth.get(block.request, -1):
            self.req_depth[block.request] = block.depth
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_blocks[s] += 1
            if self.sess_req.setdefault(s, block.request) != block.request:
                self.multi.add(s)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            r = block.request
            n = self.out_blocks.pop(r, None)
            p = self.req_prompt.pop(r, None)
            if n is not None and p is not None:
                b = min(p.bit_length(), 16)
                self.out_sum[b] += n
                self.out_cnt[b] += 1
        elif HEAP:
            self.seq += 1
            self.hidle[block.id] = block.stamp
            k = now + HIT_W * min(block.hits, HIT_CAP) - DEPTH_W * block.depth
            heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp, block.session))
        elif block.hits == 0 and self.req_depth.get(block.request, 0) < SHORT_BLOCKS:
            self.idle_cold[block.id] = block.session
        elif MID_TIER and block.hits == 0:
            self.idle_mid[block.id] = block.session
        else:
            self.idle[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.hidle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_mid.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.hidle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_mid.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            if len(out) >= n:
                return out
            out.append(bid)
        ws = self.waiting_sess
        kept = []
        if HEAP:
            heap, hidle = self.heap, self.hidle
            while heap and len(out) < n:
                e = heapq.heappop(heap)
                if hidle.get(e[2]) != e[3]:
                    continue
                if PROTECT and e[4] is not None and e[4] in ws:
                    kept.append(e)
                    continue
                del hidle[e[2]]
                out.append(e[2])
            for e in kept:
                if len(out) < n:
                    del hidle[e[2]]
                    out.append(e[2])
                    self.protected_evicted += 1
                else:
                    heapq.heappush(heap, e)
            return out
        for pool in (self.idle_cold, self.idle_mid, self.idle):
            for bid, s in pool.items():
                if len(out) >= n:
                    return out
                if s is not None and s in ws:
                    kept.append(bid)
                else:
                    out.append(bid)
        for bid in kept:
            if len(out) >= n:
                break
            out.append(bid)
            self.protected_evicted += 1
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sb = self.sess_blocks
        # estimated FCFS wait = queue length / recent admission rate
        # (in work units: prompt tokens + REQ_WORK per request, so the
        # estimate does not depend much on the admission order)
        cur = {w.request: w.prompt_tokens + REQ_WORK for w in waiting}
        ad = self.admits
        prev = self.prev_waiting
        for r in prev.keys() - cur.keys():
            ad.append((now, prev[r]))
            self.ad_work += prev[r]
        self.prev_waiting = cur
        while ad and ad[0][0] < now - RATE_WINDOW_MS:
            self.ad_work -= ad.popleft()[1]
        if self.t0 is None:
            self.t0 = now
        span = min(RATE_WINDOW_MS, now - self.t0)
        if ad and span > 30_000.0:
            w_est = sum(cur.values()) * span / self.ad_work
            if w_est > self.wmax:
                self.wmax = w_est
                self.cap = max(CAP_FLOOR_MS, CAP_FRAC * w_est)
        cutoff = now - min(AGE_CAP_MS, self.cap)
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        old, rest = [], []
        for i, w in enumerate(waiting):
            self.req_prompt[w.request] = w.prompt_tokens
            cached = sb.get(w.session, 0) * bs if CACHE_DISC and w.session is not None else 0
            b = min(w.prompt_tokens.bit_length(), 16)
            eo = bs * (self.out_sum[b] + OUT_PRIOR_BLOCKS * 5) / (self.out_cnt[b] + 5)
            cost = max(w.prompt_tokens - cached, 0) + OUT_WEIGHT * eo
            if w.preempted:
                old.append((-1, 0, i))
            elif w.first_seen <= cutoff:
                old.append(((w.first_seen // AGED_WINDOW_MS), cost, i))
            else:
                rest.append((cost, w.first_seen, i))
        if old:
            self.aged += 1
            old.sort()
        rest.sort()
        return [i for _, _, i in old] + [i for _, _, i in rest]

    def stats(self):
        agg = defaultdict(list)
        for r, p in self.req_prompt.items():
            b = "<512" if p < 512 else "<2k" if p < 2048 else "<4k" if p < 4096 else "<8k" if p < 8192 else ">=8k"
            agg[b].append(self.out_blocks.get(r, 0))
        dist = {b: [len(v), round(sum(v) / len(v), 1), sorted(v)[len(v) // 2], max(v)] for b, v in agg.items()}
        return {"wmax_ms": round(self.wmax), "cap_ms": round(self.cap),
                "out_blocks_n_mean_med_max": dist,"aged_passes": self.aged, "protected_evicted": self.protected_evicted,
                "sessions_cached": len(self.sess_blocks), "multi_sessions": len(self.multi)}
