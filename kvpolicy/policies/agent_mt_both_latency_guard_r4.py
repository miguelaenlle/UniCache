"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by
how long they have been idle, with blocks that were already reused and blocks
of sessions known to be multi-turn kept longer.

Admission: shortest predicted job first, with a hard age limit; a request
that has waited AGE_LIMIT_MS goes ahead in arrival order, so the tail stays
bounded. The job size is prefill plus decode time; the decode length is
learned online as the mean number of generated blocks of past requests with
a similar prompt length (output blocks are reported through on_cached)."""
import heapq
from collections import deque

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0    # each past reuse buys this much extra idle time
HIT_CAP = 4
MULTI_BONUS_MS = 60000.0  # blocks of sessions seen with 2+ requests
AGE_LIMIT_MS = 2000.0     # past this wait, a request is admitted in arrival order
AGE_WEIGHT = 1.0          # aging: 1 ms of waiting offsets this much predicted job time
PREFILL_MS_PER_TOKEN = 0.08
DECODE_MS_PER_BLOCK = 16 * 58.0
BIN_TOKENS = 128          # prompt-length bin for the output-length predictor
PRIOR_N = 3.0             # pseudo-count of the global mean in each bin
SETTLE_MS = 120000.0      # a request this old is assumed finished


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}   # session -> set of requests that cached blocks
        # output-length predictor
        self.out_blocks = {}  # request -> generated blocks so far
        self.pending = deque()  # (first_seen, request, bin) not yet settled
        self.seen = set()
        self.bin_n = {}
        self.bin_sum = {}
        self.tot_n = 0
        self.tot_sum = 0.0
        self.err_pred = 0.0
        self.err_global = 0.0
        self.pred_at = {}

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            self.out_blocks[r] = self.out_blocks.get(r, 0) + 1
            return
        sess = block.session
        if sess is None:
            return
        s = self.sess_reqs.get(sess)
        if s is None:
            s = self.sess_reqs[sess] = set()
        s.add(block.request)

    def on_idle(self, block, now):
        self.seq += 1
        if block.is_output:
            key = -1e18
        else:
            key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP)
            s = self.sess_reqs.get(block.session)
            if s is not None and len(s) >= 2:
                key += MULTI_BONUS_MS
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- output-length predictor ----
    def _settle(self, now):
        pending = self.pending
        while pending and now - pending[0][0] > SETTLE_MS:
            _, r, b = pending.popleft()
            n = self.out_blocks.pop(r, 0)
            p = self.pred_at.pop(r, None)
            if p is not None and self.tot_n:
                self.err_pred += abs(p - n)
                self.err_global += abs(self.tot_sum / self.tot_n - n)
            self.bin_n[b] = self.bin_n.get(b, 0) + 1
            self.bin_sum[b] = self.bin_sum.get(b, 0) + n
            self.tot_n += 1
            self.tot_sum += n

    def _predict(self, b):
        g = self.tot_sum / self.tot_n if self.tot_n else 10.0
        n = self.bin_n.get(b, 0)
        return (self.bin_sum.get(b, 0) + PRIOR_N * g) / (n + PRIOR_N)

    # ---- queue ----
    def order(self, waiting, running, now):
        self._settle(now)
        old, rest = [], []
        seen = self.seen
        for i, w in enumerate(waiting):
            b = w.prompt_tokens // BIN_TOKENS
            if w.request not in seen:
                seen.add(w.request)
                self.pending.append((now, w.request, b))
                self.pred_at[w.request] = self._predict(b)
            age = now - w.first_seen
            if w.preempted or age >= AGE_LIMIT_MS:
                old.append(i)
                continue
            toks = w.prompt_tokens - w.computed_tokens
            # cache memory held times how long it is held
            dur = PREFILL_MS_PER_TOKEN * toks + DECODE_MS_PER_BLOCK * self._predict(b)
            rest.append((toks * dur / (1.0 + AGE_WEIGHT * age), i))
        rest.sort()
        return old + [i for _, i in rest]

    def stats(self):
        return {"settled": self.tot_n, "mean_out_blocks": self.tot_sum / max(1, self.tot_n),
                "mae_pred": self.err_pred / max(1, self.tot_n),
                "mae_global": self.err_global / max(1, self.tot_n),
                "bins": len(self.bin_n)}
