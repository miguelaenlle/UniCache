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
import math
from collections import defaultdict, deque

from kvpolicy.api import Policy as Base

HEAP = True      # prompt blocks: evict smallest idle_time + HIT_W*min(hits,HIT_CAP) - DEPTH_W*depth
HIT_W = 40_000.0
HASH_TAU_MS = 1e12
REC_W = 1.0   # hash hit credit when an evicted prompt prefix is computed again  # decay time of a prefix hash's hit count
HIT_CAP = 16
DEPTH_W = 20.0
HASH_W = 1.0 # weight of a prefix's hits from earlier cached lifetimes
MULTI_W = 20_000.0  # HEAP mode: bonus for blocks of multi-request sessions
PROTECT = False
DEMOTE = False      # a session's new turn demotes the previous turn's unreused idle blocks
HOT_HITS = 1      # prompt blocks hit this often are evicted last
DEAD = True       # evict blocks that lost their prefix before anything else
MULTI_KEEP = True   # never-hit blocks of multi-request sessions skip the mid tier
HOLD_RUN = 0            # hold back long prompts while this many run (0: never)
HOLD_TOKENS = 3000        # ... whose estimated cost is at least this
HOLD_MAX_MS = 15_000.0   # ... for at most this long
MULTI_HOT = True    # all prompt blocks of multi-request sessions are evicted last
MULTI_FIRST = False # never-hit blocks of multi-request sessions go in the first tier
DISC_W = 1.0    # weight of the session's cached tokens subtracted from the cost
DUR_W = 0.0       # cost (tokens) per ms of predicted request duration
USE_SESS = True     # predict with the session's last duration before the prompt-length bucket mean
AGE_CAP_MS = 15_000.0 # absolute ceiling on the relative cap below (guards a runaway)
CAP_FRAC = 0.95           # cap = CAP_FRAC x running max of the estimated FCFS wait
CAP_FLOOR_MS = 600_000.0
RATE_WINDOW_MS = 300_000.0 # window for the admission rate
REQ_WORK = 1000            # per-request work (decode) added to prompt tokens
AGED_WINDOW_MS = 1.0
AGE_W = 0.0            # cost credit (tokens) per ms waited
SHORT_BLOCKS = 0   # never-hit prompt blocks of requests shorter than this go first
MID_TIER = False          # then never-hit blocks of long prompts, before hit ones
COLD_TIER = False        # evict never-reused blocks of one-request sessions first
OUT_WEIGHT = 0.0       # weight of the learned output length in the cost (0 was best)
OUT_PRIOR_BLOCKS = 60.0   # prior mean output length (blocks) before any request finishes  # aged requests: arrival window first, then cost


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.idle_cold = {}  # idle prompt blocks never reused, one-request sessions
        self.idle_mid = {}   # idle prompt blocks never reused, long prompts
        self.idle = {}       # other idle prompt blocks -> session, oldest first
        self.idle_hot = {}   # idle prompt blocks hit at least HOT_HITS times
        self.idle_dead = {}  # idle prompt blocks whose own request lost an earlier block
        self.req_idle = defaultdict(dict)  # request -> {idle prompt block id: depth}
        self.dead_from = {}  # request -> shallowest evicted prompt block depth
        self.dead_evicted = 0
        self.heap = []       # HEAP mode: (key, seq, id, stamp, session)
        self.hidle = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.hash_hits = {}  # prefix hash -> (decayed hits over all its cached lifetimes, time)
        self.gone = set()    # prompt hashes evicted at least once
        self.recomputed = 0
        self.sess_blocks = defaultdict(int)  # cached prompt blocks per session
        self.sess_req = {}   # session -> first request seen
        self.multi = set()   # sessions with more than one request
        self.sess_last = {}  # session -> latest request that cached a block
        self.blk_hits = {}   # idle prompt block id -> hits when it turned idle
        self.demoted = 0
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
        self.admit_t = {}    # request -> time it left the queue
        self.sess_dur = {}   # session -> duration of its latest finished request (ms)
        self.dur_sum = 0.0
        self.dur_n = 0
        self.admit_p = {}    # request -> prompt tokens, until it finishes
        self.bdur_sum = defaultdict(float)  # by prompt // 1024
        self.bdur_n = defaultdict(int)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] += 1
        else:
            if block.depth >= self.req_depth.get(block.request, -1):
                self.req_depth[block.request] = block.depth
            if REC_W and block.hash in self.gone:
                # we evicted this prefix and it came back: count it as a hit
                self.recomputed += 1
                hh = self.hash_hits
                s, t = hh.get(block.hash, (0.0, now))
                hh[block.hash] = (s * math.exp((t - now) / HASH_TAU_MS) + REC_W, now)
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_blocks[s] += 1
            if self.sess_req.setdefault(s, block.request) != block.request:
                self.multi.add(s)
            last = self.sess_last.get(s)
            if last != block.request:
                self.sess_last[s] = block.request
                if DEMOTE and last is not None:
                    # the new turn did not reuse these blocks of the previous one
                    for bid in list(self.req_idle.get(last, ())):
                        if bid in self.idle_hot and self.blk_hits.get(bid, 0) == 0:
                            del self.idle_hot[bid]
                            self.idle_cold[bid] = s
                            self.demoted += 1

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
            s, t = self.hash_hits.get(block.hash, (0.0, now))
            h = max(block.hits, HASH_W * s * math.exp((t - now) / HASH_TAU_MS))
            k = now + HIT_W * math.log2(1 + min(h, HIT_CAP)) - DEPTH_W * block.depth
            if block.session in self.multi:
                k += MULTI_W
            heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp, block.session))
        elif DEAD and block.depth > self.dead_from.get(block.request, block.depth):
            self.idle_dead[block.id] = None
            return
        elif block.hits == 0 and (self.req_depth.get(block.request, 0) < SHORT_BLOCKS
                                  or (MULTI_FIRST and block.session in self.multi)):
            self.idle_cold[block.id] = block.session
        elif MID_TIER and block.hits == 0 and not (MULTI_KEEP and block.session in self.multi):
            self.idle_mid[block.id] = block.session
        elif block.hits >= HOT_HITS or (MULTI_HOT and block.session in self.multi):
            self.idle_hot[block.id] = block.session
        else:
            self.idle[block.id] = block.session
        if not block.is_output:
            t = self.admit_t.pop(block.request, None)
            if t is not None:
                d = now - t
                self.dur_sum += d
                self.dur_n += 1
                p = self.admit_p.pop(block.request, None)
                if p is not None:
                    self.bdur_sum[p // 1024] += d
                    self.bdur_n[p // 1024] += 1
                if block.session is not None:
                    self.sess_dur[block.session] = d
        if not block.is_output and (DEAD or not HEAP):
            self.req_idle[block.request][block.id] = block.depth
            self.blk_hits[block.id] = block.hits

    def _forget(self, block):
        """Drop a prompt block from the per-request index of idle blocks."""
        ri = self.req_idle.get(block.request)
        if ri is not None:
            ri.pop(block.id, None)
            if not ri:
                del self.req_idle[block.request]

    def on_hit(self, block, now, was_idle):
        if not block.is_output:
            hh = self.hash_hits
            s, t = hh.get(block.hash, (0.0, now))
            hh[block.hash] = (s * math.exp((t - now) / HASH_TAU_MS) + 1.0, now)
        self.idle_dead.pop(block.id, None)
        self.blk_hits.pop(block.id, None)
        if not block.is_output:
            self._forget(block)
        self.idle_hot.pop(block.id, None)
        self.hidle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_mid.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if REC_W and not block.is_output:
            self.gone.add(block.hash)
        self.blk_hits.pop(block.id, None)
        if not block.is_output:
            self._forget(block)
        self.idle_hot.pop(block.id, None)
        self.hidle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_mid.pop(block.id, None)
        self.idle.pop(block.id, None)
        if self.idle_dead.pop(block.id, 0) is None:
            self.dead_evicted += 1
        if DEAD and not block.is_output:
            # later blocks of the same request lost their prefix: no longer reusable
            r, d = block.request, block.depth
            self._forget(block)
            if d < self.dead_from.get(r, d + 1):
                self.dead_from[r] = d
                ri = self.req_idle.get(r)
                if ri:
                    for bid in [b for b, dep in ri.items() if dep > d]:
                        del ri[bid]
                        for pool in (self.idle_cold, self.idle_mid, self.idle, self.idle_hot, self.hidle):
                            pool.pop(bid, None)
                        self.idle_dead[bid] = None
                    if not ri:
                        del self.req_idle[r]
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_dead:
            if len(out) >= n:
                return out
            out.append(bid)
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
        for pool in (self.idle_cold, self.idle_mid, self.idle, self.idle_hot):
            for bid, s in pool.items():
                if len(out) >= n:
                    return out
                if PROTECT and s is not None and s in ws:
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
            self.admit_t[r] = now
            self.admit_p[r] = self.req_prompt.get(r, 0)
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
        sd = self.sess_dur
        gd = self.dur_sum / self.dur_n if self.dur_n else 0.0
        for i, w in enumerate(waiting):
            self.req_prompt[w.request] = w.prompt_tokens
            cached = DISC_W * sb.get(w.session, 0) * bs if w.session is not None else 0
            b = min(w.prompt_tokens.bit_length(), 16)
            eo = bs * (self.out_sum[b] + OUT_PRIOR_BLOCKS * 5) / (self.out_cnt[b] + 5)
            cost = max(w.prompt_tokens - cached, 0) + OUT_WEIGHT * eo
            if DUR_W:
                d = sd.get(w.session) if USE_SESS else None
                if d is None:
                    k = w.prompt_tokens // 1024
                    n = self.bdur_n.get(k, 0)
                    d = (self.bdur_sum.get(k, 0.0) + 5 * gd) / (n + 5)
                cost += DUR_W * d
            if w.preempted:
                old.append((-1, 0, i))
            elif w.first_seen <= cutoff:
                old.append(((w.first_seen // AGED_WINDOW_MS), cost, i))
            else:
                rest.append((cost - AGE_W * (now - w.first_seen), w.first_seen, i))
        if old:
            self.aged += 1
            old.sort()
        rest.sort()
        if HOLD_RUN and running >= HOLD_RUN:
            rest = [e for e in rest if e[0] < HOLD_TOKENS or e[1] <= now - HOLD_MAX_MS]
        return [i for _, _, i in old] + [i for _, _, i in rest]

    def stats(self):
        agg = defaultdict(list)
        for r, p in self.req_prompt.items():
            b = "<512" if p < 512 else "<2k" if p < 2048 else "<4k" if p < 4096 else "<8k" if p < 8192 else ">=8k"
            agg[b].append(self.out_blocks.get(r, 0))
        dist = {b: [len(v), round(sum(v) / len(v), 1), sorted(v)[len(v) // 2], max(v)] for b, v in agg.items()}
        ds = sorted(self.sess_dur.values())
        return {"recomputed_blocks": self.recomputed, "dur_n": self.dur_n, "dur_mean": round(self.dur_sum / max(self.dur_n, 1)),
                "sess_dur_p10_50_90": [round(ds[int(len(ds) * q)]) for q in (0.1, 0.5, 0.9)] if ds else [],
                "bucket_dur": {k: [self.bdur_n[k], round(self.bdur_sum[k] / self.bdur_n[k])] for k in sorted(self.bdur_n)},
                "demoted": self.demoted, "wmax_ms": round(self.wmax), "cap_ms": round(self.cap),
                "out_blocks_n_mean_med_max": dist,"aged_passes": self.aged, "dead_evicted": self.dead_evicted, "protected_evicted": self.protected_evicted,
                "sessions_cached": len(self.sess_blocks), "multi_sessions": len(self.multi)}
