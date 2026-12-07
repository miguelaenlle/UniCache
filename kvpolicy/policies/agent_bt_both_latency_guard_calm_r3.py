"""Joint policy.

Eviction: generated-token blocks first (never reused). Prompt blocks are kept
in one LRU heap keyed by the time they turned idle plus a class bonus: blocks
that were already reused, and blocks of sessions with 2+ turns, are kept as
if they had gone idle later.

Admission: shortest predicted job first, with aging and a hard deadline so the
tail does not starve. Decode dominates a request's time, and on this traffic
output length depends strongly on prompt length (short prompts write long
answers) and on turn (follow-ups write short answers), so the prediction is the
mean output seen so far for the request's (prompt-length bucket, turn), blended
with the session's own past turns, learned online from finished requests."""
import heapq
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_BLOCKS_PER_S = 250.0 # each second waited counts as this much less memory-time (block^2)
DEADLINE_MS = 380000.0   # a request waiting longer than this jumps ahead, oldest first
PRIOR_N = 20.0           # pseudo-count of the prior below
PRIOR_MEAN = 150.0       # output blocks, before any request has finished
TURN_K = 10.0            # weight of the bucket mean against the (bucket, turn) mean
LEN_K = 3.0              # weight of the bucket mean against the exact-prompt-length mean
SESSION_K = 3.0         # weight of the bucket mean against a session's own past turns
HOT_BONUS_MS = 600000.0  # a reused block is kept as if it went idle this much later
SESS_BONUS_MS = 300000.0 # same for unreused blocks of sessions with 2+ turns


def bucket(prompt_tokens):
    """Half-octave prompt-length bucket."""
    b = prompt_tokens.bit_length()
    if b < 2:
        return 2 * b
    return 2 * b + ((prompt_tokens >> (b - 2)) & 1)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # insertion-ordered: oldest idle first
        self.heap = []       # prompt blocks: (idle time + class bonus, seq, id, stamp)
        self.idle = {}       # id -> (stamp, class) of idle prompt blocks
        self.seq = 0
        self.hot_bonus = params.get("hot_bonus_ms", HOT_BONUS_MS)
        self.sess_bonus = params.get("sess_bonus_ms", SESS_BONUS_MS)
        self.ev_hash = {}    # hash -> class of evicted prompt blocks
        self.recomp = defaultdict(int)
        self.ev_cls = defaultdict(int)
        self.out_cnt = defaultdict(int)      # request -> output blocks so far
        self.req_bucket = {}                 # request -> (bucket, turn, session)
        self.done = set()
        self.b_sum = defaultdict(float)      # bucket -> output blocks of finished requests
        self.b_n = defaultdict(int)
        self.s_sum = defaultdict(float)      # session -> output blocks of its finished turns
        self.s_n = defaultdict(int)
        self.bt_sum = defaultdict(float)     # (bucket, later turn?) -> output blocks
        self.bt_n = defaultdict(int)
        self.bt_sq = defaultdict(float)      # (bucket, later turn?) -> sum of squared output blocks
        self.l_sum = defaultdict(float)      # exact prompt length -> output blocks
        self.l_sq = defaultdict(float)
        self.l_n = defaultdict(int)
        self.s_seen = defaultdict(int)      # session -> requests seen
        self.req_turn = {}                   # request -> 0 first turn, 1 later turn
        self.age = params.get("age", AGE_BLOCKS_PER_S)
        self.deadline = params.get("deadline_ms", DEADLINE_MS)
        self.pre_seen = set()
        self.resident = 0    # blocks in the cache (held or idle)
        self.skipped = 0

    # ---- cache ----
    def on_cached(self, block, now):
        self.resident += 1
        if block.is_output:
            self.out_cnt[block.request] += 1
        else:
            e = self.ev_hash.pop(block.hash, None)
            if e is not None:
                self.recomp[e] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            r = block.request
            if r not in self.done:
                self.done.add(r)
                info = self.req_bucket.pop(r, None)
                if info is not None:
                    b, t, s, plen = info
                    o = self.out_cnt.pop(r, 0)
                    self.l_sum[plen] += o
                    self.l_sq[plen] += o * o
                    self.l_n[plen] += 1
                    self.b_sum[b] += o
                    self.b_n[b] += 1
                    self.bt_sum[b, t] += o
                    self.bt_sq[b, t] += o * o
                    self.bt_n[b, t] += 1
                    if s is not None:
                        self.s_sum[s] += o
                        self.s_n[s] += 1
            return
        if block.hits > 0:
            cls, off = "hot", self.hot_bonus
        elif block.session is not None and self.s_seen.get(block.session, 0) >= 2:
            cls, off = "sess", self.sess_bonus
        else:
            cls, off = "cold", 0.0
        self.seq += 1
        self.idle[block.id] = (block.stamp, cls)
        heapq.heappush(self.heap, (now + off, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.resident -= 1
        self.idle_out.pop(block.id, None)
        e = self.idle.pop(block.id, None)
        if e is not None:
            self.ev_cls[e[1]] += 1
            self.ev_hash[block.hash] = e[1]

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        heap, idle = self.heap, self.idle
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            e = idle.get(bid)
            if e is not None and e[0] == stamp:
                v.append(bid)  # stays in `idle` until on_evicted records its class
        return v

    # ---- queue ----
    def predict(self, b, t=None):
        m = (self.b_sum.get(b, 0.0) + PRIOR_N * PRIOR_MEAN) / (self.b_n.get(b, 0) + PRIOR_N)
        if t is None:
            return m
        k = (b, t)
        return (self.bt_sum.get(k, 0.0) + TURN_K * m) / (self.bt_n.get(k, 0) + TURN_K)

    def predict2(self, b, t):
        """Mean and mean square of output blocks for (bucket, turn)."""
        m = self.predict(b)
        k = (b, t)
        n = self.bt_n.get(k, 0) + TURN_K
        return ((self.bt_sum.get(k, 0.0) + TURN_K * m) / n,
                (self.bt_sq.get(k, 0.0) + TURN_K * 2.0 * m * m) / n)

    def order(self, waiting, running, now):
        rb = self.req_bucket
        rt = self.req_turn
        for w in waiting:
            r = w.request
            if r not in rt:
                t = 0
                if w.session is not None:
                    t = 1 if self.s_seen[w.session] else 0
                    self.s_seen[w.session] += 1
                rt[r] = t
                if r not in self.done:
                    rb[r] = (bucket(w.prompt_tokens), t, w.session, w.prompt_tokens)
            if w.preempted:
                self.pre_seen.add(r)
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        age = self.age
        deadline = self.deadline
        s_n, s_sum = self.s_n, self.s_sum
        l_n, l_sum, l_sq = self.l_n, self.l_sum, self.l_sq
        pred = {}
        keys = []
        bs = self.block_size
        for i, w in enumerate(waiting):
            b = (bucket(w.prompt_tokens), rt[w.request])
            pe = pred.get(b)
            if pe is None:
                pe = pred[b] = self.predict2(*b)
            p, e2 = pe
            ln = l_n.get(w.prompt_tokens, 0)
            if ln:
                L = w.prompt_tokens
                p, e2 = ((p * LEN_K + l_sum[L]) / (LEN_K + ln),
                         (e2 * LEN_K + l_sq[L]) / (LEN_K + ln))
            sn = s_n.get(w.session, 0) if w.session is not None else 0
            if sn:
                q = (p * SESSION_K + s_sum[w.session]) / (SESSION_K + sn)
                e2 *= (q / p) ** 2
                p = q
            waited = now - w.first_seen
            if w.preempted:
                keys.append((0, 0.0, i))
            elif waited > deadline:
                keys.append((1, -waited, i))  # overdue: oldest first
            else:
                # expected KV memory-time: prompt held for the whole decode, output growing
                size = (w.prompt_tokens / bs) * p + 0.5 * e2
                keys.append((2, size - age * waited / 1000.0, i))
        keys.sort()
        # The engine stops at the first request that does not fit, so move requests
        # whose prompt does not fit in the free blocks behind those that do. Preempted
        # and overdue requests keep their place at the front.
        free = self.capacity_blocks - (self.resident - len(self.idle) - len(self.idle_out)) - running
        if running >= 32:
            return [k[2] for k in keys]
        out, later = [], []
        for k in keys:
            i = k[2]
            if k[0] < 2:
                out.append(i)
                continue
            need = -(-waiting[i].prompt_tokens // bs)
            if need <= free:
                free -= need
                out.append(i)
            else:
                later.append(i)
        if later and out and len(out) < len(keys):
            self.skipped += 1
        out.extend(later)
        return out

    def stats(self):
        return {"bucket_mean_out": {str(b): [self.b_n[b], round(self.predict(b), 1)]
                                    for b in sorted(self.b_n)},
                "turn_mean_out": {"%d/%d" % k: [self.bt_n[k], round(self.bt_sum[k] / self.bt_n[k], 1)]
                                  for k in sorted(self.bt_n)},
                "evicted_by_class": dict(self.ev_cls),
                "recomputed_by_class": dict(self.recomp),
                "preempted_requests": len(self.pre_seen),
                "fit_reorders": self.skipped,
                "lengths_seen": len(self.l_n),
                "lengths_repeated": sum(1 for v in self.l_n.values() if v > 1),
                "finished_on_repeated_length": sum(v for v in self.l_n.values() if v > 1),
                "idle_prompt": len(self.idle)}
