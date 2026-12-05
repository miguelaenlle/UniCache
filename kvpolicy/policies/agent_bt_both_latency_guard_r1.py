"""Joint policy.

Eviction: generated-token blocks first (never reused), then least recently used.
Admission: shortest predicted job first. Decode dominates service time, and the
output length is predicted from the prompt length bucket (learned online from
finished requests; short prompts generate far longer answers here). Requests
waiting longer than AGE_GUARD_MS go first, oldest first, to protect the tail."""
import math
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_GUARD_MS = 800000.0
PRIOR_W = 20.0          # pseudo-count of the prior per bucket
PRIOR_OUT = 250.0       # prior mean output blocks for a bucket with no data
PREFILL_W = 0.5         # one uncached prompt token costs this many decode tokens
LEVELS = (1, 2, 4, 16) # bucket widths: 1/k of a doubling of prompt length
SESS_W = 0.25        # weight of the session's last output length


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle generated-token blocks (never reused)
        self.idle = {}       # idle prompt blocks never reused, oldest idle first
        self.idle_hot = {}   # idle prompt blocks reused at least once, oldest idle first
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.req_out = defaultdict(int)      # request -> output blocks so far
        self.req_bucket = {}                 # request -> prompt tokens (until done)
        self.req_sess = {}                   # request -> session (until done)
        self.req_feat = {}                   # request -> (prompt tokens, turn class)
        self.sess_turns = {}                 # session -> requests seen
        self.b_n = defaultdict(float)        # (level, bucket) -> finished requests
        self.b_sum = defaultdict(float)      # (level, bucket) -> their output blocks
        self.sess_last = {}                  # session -> output blocks of its last finished turn
        self.pred_cache = {}                 # prompt tokens -> predicted output blocks
        self.preempted = {}
        self.n_calls = 0
        self.guarded = 0

    @staticmethod
    def keys(f):
        p, tc = f
        l = math.log2(max(p, 1))
        ks = [(k, int(k * l)) for k in LEVELS]
        ks.append((-2, int(2 * l), tc))
        return ks

    def pred_out(self, f):
        """Output blocks predicted from (prompt length, turn class): each finer
        bucket shrinks towards the coarser one."""
        v = self.pred_cache.get(f)
        if v is None:
            v = PRIOR_OUT
            for key in self.keys(f):
                v = (self.b_sum.get(key, 0.0) + v * PRIOR_W) / (self.b_n.get(key, 0.0) + PRIOR_W)
            self.pred_cache[f] = v
        return v

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.req_out[block.request] += 1
        elif block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif block.hits > 0:
            self.idle_hot[block.id] = None
        else:
            self.idle[block.id] = None
        p = self.req_bucket.pop(block.request, None)
        if p is not None:  # request finished: learn its output length
            o = self.req_out.pop(block.request, 0)
            for key in self.keys(p):
                self.b_n[key] += 1.0
                self.b_sum[key] += o
            s = self.req_sess.pop(block.request, None)
            if s is not None:
                self.sess_last[s] = o
            self.pred_cache.clear()

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_hot.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_hot.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = self.sess_blocks
            s[block.session] -= 1
            if s[block.session] <= 0:
                del s[block.session]

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.idle_hot, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_calls += 1
        rf = self.req_feat
        for w in waiting:
            if w.request not in rf:
                tc = 0
                if w.session is not None:
                    t = self.sess_turns[w.session] = self.sess_turns.get(w.session, 0) + 1
                    tc = 0 if t == 1 else (1 if t <= 5 else 2)
                    self.req_sess[w.request] = w.session
                rf[w.request] = self.req_bucket[w.request] = (w.prompt_tokens, tc)
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        sb, bs, sl = self.sess_blocks, self.block_size, self.sess_last
        old, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted and w.request not in self.preempted:
                self.preempted[w.request] = None
            if now - w.first_seen > AGE_GUARD_MS:
                old.append((w.first_seen, i))
                continue
            out = self.pred_out(rf[w.request])
            cached = 0
            if w.session is not None:
                cached = sb.get(w.session, 0) * bs
                last = sl.get(w.session)
                if last is not None:
                    out += SESS_W * (last - out)
            cost = out * bs + max(w.prompt_tokens - cached, 0) * PREFILL_W
            rest.append((cost, w.first_seen, i))
        if old:
            self.guarded += 1
            old.sort()
        rest.sort()
        return [i for _, i in old] + [i for _, _, i in rest]

    def stats(self):
        return {
            "calls": self.n_calls,
            "guarded": self.guarded,
            "preempted_requests": len(self.preempted),
            "turn_levels": {"%d:%d:%d" % k: [int(self.b_n[k]), round(self.b_sum[k] / self.b_n[k], 1)]
                            for k in sorted(self.b_n) if k[0] == -2},
        }
