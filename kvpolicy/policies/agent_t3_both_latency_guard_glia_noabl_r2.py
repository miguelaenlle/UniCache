"""Joint policy: eviction that drops never-reused output blocks first, then prompt
blocks by recency with a bonus for blocks that have been reused, keeping blocks
of sessions that are waiting in the queue; admission in arrival order."""
import heapq
import math
import random
from collections import Counter, OrderedDict

from kvpolicy.api import Policy as Base

# Eviction bonuses as fractions of the measured idle age at eviction (sub 4 used fixed
# 20 s / 40 s against a ~79 s idle age; sub 10 without the hit bonus: +1.1%, noise level).
HIT_FRAC = 0.25  # per doubling of the block's hit count
MULTI_FRAC = 0.25  # block of a session that has already had 2+ requests
USE_SJF = False  # sub 9: bounded predicted-SJF admission, within noise
USE_PREV_SJF = False  # sub 14: reorder only by the session's previous output length (+0.5%, worst TTFT 16.3 s)
JITTER_MS = 0.0  # noise-floor probe (sub 8 used 5000, seed 7): random offset per distinct idle time
JITTER_SEED = 11
LAMBDA = 1.0  # weight of predicted service time in the admission key
CAP_MS = 5000.0  # most a request can be overtaken by later arrivals' head start
PREV_WEIGHT = 0.55  # corr of consecutive turns' output lengths (measured, sub 6)
DEFAULT_OUT_BLOCKS = 14.0


def _corr(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    return round(sxy / math.sqrt(sxx * syy), 3) if sxx and syy else None


def _pct(s, q):
    return int(s[min(len(s) - 1, int(len(s) * q))]) if s else None


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}  # insertion-ordered: oldest idle first; id -> idle time
        self.heap = []      # (key, seq, id, stamp, session) for prompt blocks
        self.idle = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.waiting_sessions = set()
        self.c = Counter()
        self.age_sum = 0.0
        self.age_ewma = 80000.0  # idle age of evicted prompt blocks, ms
        self.rng = random.Random(JITTER_SEED)
        self.ewma_min = self.ewma_max = self.age_ewma
        self.adm_t = {}  # request -> time of its first cache event (admission, stats)
        self.fob_t = {}  # request -> time of its first output block (stats)
        self.skipped = {}  # block id -> session, passed over by the protection (stats)
        self.ev_age = Counter()  # prompt evictions by idle-age bucket (stats)
        self.rc_age = Counter()  # recomputes by idle-age bucket at eviction (stats)
        self.jit_now = None
        self.jit = 0.0
        self.p_lru = OrderedDict()  # idle prompt blocks in idle order (stats)
        self.plen = {}  # request -> prompt tokens (stats)
        self.outn = {}  # request -> generated blocks (stats)
        self.last_out = {}  # request -> time of its last output block (stats)
        self.seen_req = {}  # request -> (first_seen, class) (stats)
        self.prev_wait = set()
        self.waits = {}  # class -> queue waits (stats)
        self.lat = {}  # class -> admitted-to-last-output-block (stats)
        self.adm = {}  # request -> (admit time, class)
        self.turns = {}  # session -> requests seen so far
        self.sess_reqs = {}  # session -> its requests in order (stats)
        self.q_tot = 0
        self.q_sig = 0
        self.done = {}  # finished request -> generated blocks
        self.cls_sum = {}
        self.cls_n = {}
        self.blk_ms = 300.0  # measured time to generate one 16-token block
        self.ev_info = {}  # evicted prompt hash -> (time, session, depth, hits, turns) (stats)
        self.done_at = {}  # request -> time its output blocks turned idle (stats)
        self.gaps = []  # turn 2+: arrival - previous request's end (stats)
        self.first_depth = {}  # request -> depth of its first computed prompt block
        self.ev_cat = Counter()  # evictions per block category (stats)
        self.rc_cat = Counter()  # recomputes per category of the evicted block (stats)

    def category(self, block):
        """Features known when a prompt block is evicted: did its request start with a
        cache hit (shared head), depth bucket, hits, session had 2+ requests."""
        fd = self.first_depth.get(block.request, 0)
        d = block.depth
        return "%s|%s|%s|%s" % (
            "head_hit" if fd > 0 else "head_miss",
            "d<8" if d < 8 else ("d8-31" if d < 32 else "d32+"),
            "h0" if block.hits == 0 else "h1+",
            "multi" if self.turns.get(block.session, 0) >= 2 else "single")

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = now
            r = block.request
            if r not in self.done and r in self.seen_req:
                n = self.outn.get(r, 0)
                self.done[r] = n
                self.done_at[r] = now
                cls = self.seen_req[r][1]
                self.cls_sum[cls] = self.cls_sum.get(cls, 0) + n
                self.cls_n[cls] = self.cls_n.get(cls, 0) + 1
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        self.p_lru[block.id] = now
        if now != self.jit_now:
            self.jit_now = now
            self.jit = self.rng.random() * JITTER_MS
        # bonuses scale with the measured idle age at eviction (~79 s on the dev trace)
        a = self.age_ewma
        key = now + self.jit + HIT_FRAC * a * math.log2(1 + block.hits)
        if self.turns.get(block.session, 0) >= 2:
            key += MULTI_FRAC * a
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.p_lru.pop(block.id, None)
        self.c["hit_prompt"] += 1
        self.c["hit_first_reuse" if block.hits <= 1 else "hit_repeat_reuse"] += 1
        if self.skipped.pop(block.id, None) is not None:
            self.c["protect_skipped_then_hit"] += 1

    def on_evicted(self, block, now):
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.p_lru.pop(block.id, None)
        if self.skipped.pop(block.id, None) is not None:
            self.c["protect_skipped_then_evicted"] += 1
        if block.is_output:
            self.c["ev_out"] += 1
        else:
            cat = self.category(block)
            self.ev_cat[cat] += 1
            age = now - block.idle_since if block.idle_since is not None else 0
            ab = ("age<30s" if age < 30000 else "age30-60s" if age < 60000 else
                  "age60-90s" if age < 90000 else "age90-150s" if age < 150000 else "age150s+")
            self.ev_age[ab] += 1
            self.ev_info[block.hash] = (now, block.session, block.depth, block.hits,
                                        self.turns.get(block.session, 0), cat, ab)
            self.c["ev_prompt"] += 1
            self.c["ev_prompt_was_hit"] += block.hits > 0
            if block.idle_since is not None:
                self.age_sum += age
                self.age_ewma += 0.001 * (age - self.age_ewma)
                self.ewma_min = min(self.ewma_min, self.age_ewma)
                self.ewma_max = max(self.ewma_max, self.age_ewma)
        self.c["last_ms"] = int(now)

    def select_victims(self, n, now):
        victims = []
        oldest_prompt = next(iter(self.p_lru.values()), None)
        for bid, t in self.out_idle.items():
            if len(victims) >= n:
                return victims
            if oldest_prompt is not None and t > oldest_prompt:
                self.c["ev_out_lru_would_take_prompt"] += 1
            victims.append(bid)
        heap, idle, ws = self.heap, self.idle, self.waiting_sessions
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            if idle.get(e[2]) != e[3]:
                continue
            if e[4] is not None and e[4] in ws:
                deferred.append(e)
                continue
            del idle[e[2]]
            victims.append(e[2])
        for e in deferred:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
                self.c["protect_used"] += 1
            else:
                heapq.heappush(heap, e)
                self.c["protect_skipped"] += 1
                if e[2] not in self.skipped:
                    self.c["protect_skipped_distinct"] += 1
                    self.skipped[e[2]] = e[4]
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        plen = self.plen
        cur = set()
        for w in waiting:
            r = w.request
            cur.add(r)
            plen[r] = w.prompt_tokens
            if w.preempted and r not in self.prev_wait:
                self.c["preempt_events"] += 1
            if r not in self.seen_req:
                t = 1
                if w.session is not None:
                    t = self.turns.get(w.session, 0) + 1
                    self.turns[w.session] = t
                    sr = self.sess_reqs.setdefault(w.session, [])
                    if sr and sr[-1] in self.done_at:
                        self.gaps.append(w.first_seen - self.done_at[sr[-1]])
                    sr.append(r)
                p = w.prompt_tokens
                cls = ("t1" if t == 1 else "t2+") + ("_lt512" if p < 512 else "_512+")
                self.seen_req[r] = (w.first_seen, cls)
            reqs = self.sess_reqs.get(w.session)
            self.q_tot += 1
            if reqs and len(reqs) >= 2 and reqs[-2] in self.outn:
                self.q_sig += 1
        for r in self.prev_wait - cur:
            fs, cls = self.seen_req[r]
            self.waits.setdefault(cls, []).append(now - fs)
            self.adm[r] = (fs, cls)
        self.prev_wait = cur
        # Bounded shortest-predicted-job-first: key = arrival + predicted service,
        # capped, so a request is overtaken only by requests arriving < CAP after it.
        if USE_PREV_SJF:
            # Only requests whose session's previous output length is known move:
            # by PREV_WEIGHT x (previous output - mean output) blocks of decode time,
            # capped at +-CAP_MS. Everyone else keeps their arrival time as key.
            n_all = sum(self.cls_n.values())
            m = sum(self.cls_sum.values()) / n_all if n_all >= 20 else DEFAULT_OUT_BLOCKS
            keys, moved = [], 0
            for i, w in enumerate(waiting):
                k = w.first_seen
                reqs = self.sess_reqs.get(w.session)
                if reqs and len(reqs) >= 2 and reqs[-1] == w.request and reqs[-2] in self.done:
                    dev = PREV_WEIGHT * (self.done[reqs[-2]] - m) * self.blk_ms
                    k += max(-CAP_MS, min(CAP_MS, dev))
                    moved += 1
                keys.append((k, i))
            keys.sort()
            out = [i for _, i in keys]
            if moved and out != list(range(len(waiting))):
                self.c["prev_sjf_reordered_passes"] += 1
            return out
        if not USE_SJF:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            pred = self.predict(w)
            keys.append((w.first_seen + min(CAP_MS, LAMBDA * pred * self.blk_ms), i))
        keys.sort()
        return [i for _, i in keys]

    def class_mean(self, cls):
        n = self.cls_n.get(cls, 0)
        if n < 20:
            return DEFAULT_OUT_BLOCKS
        return self.cls_sum[cls] / n

    def predict(self, w):
        r = w.request
        cls = self.seen_req[r][1]
        m = self.class_mean(cls)
        reqs = self.sess_reqs.get(w.session)
        if reqs and len(reqs) >= 2:
            k = reqs.index(r) if r in reqs else -1
            if k > 0 and reqs[k - 1] in self.done:
                return PREV_WEIGHT * self.done[reqs[k - 1]] + (1 - PREV_WEIGHT) * m
        return m

    def on_cached(self, block, now):
        if not block.is_output:
            ev = self.ev_info.pop(block.hash, None)
            if ev is not None:  # recomputed after an eviction
                c = self.c
                dt = now - ev[0]
                c["rc_total"] += 1
                c["rc_same_session" if ev[1] is not None and ev[1] == block.session else "rc_other_session"] += 1
                c["rc_dt_lt30s" if dt < 30000 else ("rc_dt_30_120s" if dt < 120000 else "rc_dt_gt120s")] += 1
                c["rc_ev_hits0" if ev[3] == 0 else "rc_ev_hits1+"] += 1
                c["rc_depth_lt8" if ev[2] < 8 else "rc_depth_8+"] += 1
                c["rc_ev_turns1" if ev[4] <= 1 else "rc_ev_turns2+"] += 1
                self.rc_cat[ev[5]] += 1
                self.rc_age[ev[6]] += 1
            r = block.request
            if r not in self.adm_t:
                self.adm_t[r] = now
            if r not in self.first_depth:
                self.first_depth[r] = block.depth
            return
        if block.is_output:
            r = block.request
            if r not in self.adm_t:
                self.adm_t[r] = now
            if r not in self.fob_t:
                self.fob_t[r] = now
            self.outn[r] = self.outn.get(r, 0) + 1
            t = self.last_out.get(r)
            if t is not None and now - t < 5000:
                self.blk_ms += 0.01 * (now - t - self.blk_ms)
            self.last_out[r] = now

    def stats(self):
        d = dict(self.c)
        # correlation between prompt length and generated blocks
        xs, ys = [], []
        for r, p in self.plen.items():
            xs.append(p)
            ys.append(self.outn.get(r, 0))
        if len(xs) > 2:
            d["corr_prompt_out"] = _corr(xs, ys)
            d["mean_out_blocks"] = round(sum(ys) / len(ys), 2)
        # does a session's previous output length predict its next one?
        px, py = [], []
        for reqs in self.sess_reqs.values():
            for a, b in zip(reqs, reqs[1:]):
                px.append(self.outn.get(a, 0))
                py.append(self.outn.get(b, 0))
        if len(px) > 2:
            d["corr_prev_turn_out"] = _corr(px, py)
        if self.c["ev_prompt"]:
            d["mean_idle_age_at_evict_ms"] = int(self.age_sum / self.c["ev_prompt"])
        # queue wait (first seen -> admitted) and approx latency per class
        # wait = first seen -> first cache event; ttft16 = first seen -> first output block
        # (16 tokens, so ~15 decode steps after the true first token)
        ws, tt, lat = {}, {}, {}
        for r, (fs, cls) in self.seen_req.items():
            if r in self.adm_t:
                ws.setdefault(cls, []).append(self.adm_t[r] - fs)
                ws.setdefault("all", []).append(self.adm_t[r] - fs)
            if r in self.fob_t:
                tt.setdefault(cls, []).append(self.fob_t[r] - fs)
            if r in self.last_out:
                lat.setdefault(cls, []).append(self.last_out[r] - fs)
                lat.setdefault("all", []).append(self.last_out[r] - fs)
        for cls, w in sorted(ws.items()):
            s = sorted(w)
            d["wait_" + cls + "_n_mean_p50_p99_max"] = [
                len(s), int(sum(s) / len(s)), _pct(s, 0.5), _pct(s, 0.99), int(s[-1])]
        for cls, w in sorted(tt.items()):
            s = sorted(w)
            d["ttft16_" + cls + "_p99_max"] = [_pct(s, 0.99), int(s[-1])]
        for cls, ls in sorted(lat.items()):
            d["lat_" + cls] = [len(ls), int(sum(ls) / len(ls))]
        d["seen_without_adm"] = sum(1 for r in self.seen_req if r not in self.adm_t)
        d["idle_age_ewma_min_max_final"] = [int(self.ewma_min), int(self.ewma_max), int(self.age_ewma)]
        d["recompute_by_age_ev_rc_rate"] = {
            k: [n, self.rc_age[k], round(self.rc_age[k] / n, 3)] for k, n in sorted(self.ev_age.items())}
        if self.gaps:
            g = sorted(self.gaps)
            d["turn_gap_ms_n_p10_p50_p90"] = [len(g), _pct(g, 0.1), _pct(g, 0.5), _pct(g, 0.9)]
        d["recompute_by_cat_ev_rc_rate"] = {
            k: [n, self.rc_cat[k], round(self.rc_cat[k] / n, 3)]
            for k, n in sorted(self.ev_cat.items()) if n >= 50}
        d["blk_ms"] = round(self.blk_ms, 1)
        d["class_mean_out"] = {k: round(self.class_mean(k), 1) for k in self.cls_n}
        if self.q_tot:
            d["queue_share_with_prev_out"] = round(self.q_sig / self.q_tot, 3)
        # output length by turn class (size signal for admission)
        by = {}
        for r, (fs, cls) in self.seen_req.items():
            by.setdefault(cls, []).append(self.outn.get(r, 0))
        for cls, v in sorted(by.items()):
            d["out_blocks_" + cls] = round(sum(v) / len(v), 1)
        return d
