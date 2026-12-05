"""Tiered LRU eviction; admission by predicted smallest memory-time first, with a tail guard.

Generated length dominates service time here and falls with prompt length
(short prompts generate the most, ~10k tokens; long prompts ~1.5k). The KV
cache, not the 32-request limit, is what binds, so a job's size is its
predicted memory-time, o * (w*P + o/2) for prompt P and predicted output o.
o is learned online per half-octave prompt-length bucket from the output
blocks requests produce, blended with the session's previous turn.

Tail guard: preempted requests, requests that have waited longer than
DEADLINE_MS, and requests overtaken by more than MAX_OVERTAKES later arrivals
go first, oldest first.

Eviction: generated blocks first (never reused), then prompt blocks never
reused, then prompt blocks that were reused; least recently idle first in each."""
from itertools import islice

from kvpolicy.api import Policy as Base

DEADLINE_MS = 900_000.0
MAX_OVERTAKES = 300     # past this many later arrivals admitted first, a request is late too
PREV_W = 0.7            # weight of the session's previous output in the prediction
P_WEIGHT = 0.7          # weight of prompt tokens in the job-size key o * (w*P + o/2)
# prior mean generated tokens per log2(prompt_tokens) bucket (measured)
_COARSE = {8: 9000.0, 9: 6500.0, 10: 5000.0, 11: 1750.0, 12: 1900.0, 13: 1600.0, 14: 1600.0}
PRIOR = {b: _COARSE[b // 2] for b in range(16, 30)}
PRIOR_N = 10


def pbucket(t):
    """Half-octave bucket of the prompt length: 16..29."""
    t = max(1, int(t))
    n = t.bit_length()
    half = 1 if n >= 2 and (t >> (n - 2)) & 1 else 0
    return max(16, min(29, 2 * n + half))


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}
        self.t_out, self.t_cold, self.t_hot = {}, {}, {}  # insertion-ordered idle tiers
        self.out_blocks = {}     # request -> output blocks so far
        self.req_bucket = {}     # request -> prompt bucket, until it finishes
        self.done = set()
        self.sum = {b: PRIOR[b] * PRIOR_N for b in PRIOR}
        self.cnt = {b: PRIOR_N for b in PRIOR}
        self.sess_out = {}       # session -> output tokens of its last finished turn
        self.prev_waiting = {}   # request -> first_seen, as of the last order call
        self.overtaken = {}      # request -> later arrivals admitted ahead of it
        self.max_ov = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            self.out_blocks[r] = self.out_blocks.get(r, 0) + 1

    def on_idle(self, block, now):
        self.idle[block.id] = None
        if block.is_output:
            self.t_out[block.id] = None
        elif block.hits:
            self.t_hot[block.id] = None
        else:
            self.t_cold[block.id] = None
        r = block.request
        if r not in self.done and r in self.req_bucket:
            # first block to turn idle: the request has finished
            self.done.add(r)
            b = self.req_bucket.pop(r)
            out = self.out_blocks.pop(r, 0) * self.block_size
            self.sum[b] += out
            self.cnt[b] += 1
            self.sess_out[block.session] = out

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def _drop(self, bid):
        if self.idle.pop(bid, 0) is None:
            self.t_out.pop(bid, None)
            self.t_cold.pop(bid, None)
            self.t_hot.pop(bid, None)

    def select_victims(self, n, now):
        # generated blocks are never reused; then unshared prompt blocks; then shared
        v = list(islice(self.t_out, n))
        for tier in (self.t_cold, self.t_hot):
            if len(v) >= n:
                break
            v.extend(islice(tier, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        # overtakes: how many later arrivals were admitted ahead of each waiting request
        cur = {w.request: w.first_seen for w in waiting}
        ov = self.overtaken
        gone = [f for r, f in self.prev_waiting.items() if r not in cur]
        if gone:
            for r, f0 in cur.items():
                k = 0
                for f in gone:
                    if f > f0:
                        k += 1
                if k:
                    ov[r] = ov.get(r, 0) + k
            for r in [r for r in ov if r not in cur]:
                if ov[r] > self.max_ov:
                    self.max_ov = ov[r]
                del ov[r]
        self.prev_waiting = cur

        late, rest = [], []
        rb, s, c = self.req_bucket, self.sum, self.cnt
        for i, w in enumerate(waiting):
            b = pbucket(w.prompt_tokens)
            if w.request not in rb and w.request not in self.done:
                rb[w.request] = b
            if w.preempted or now - w.first_seen > DEADLINE_MS or ov.get(w.request, 0) > MAX_OVERTAKES:
                late.append((w.first_seen, i))
            else:
                o = s[b] / c[b]
                prev = self.sess_out.get(w.session)
                if prev is not None:
                    o = (1 - PREV_W) * o + PREV_W * prev
                rest.append((o * (P_WEIGHT * w.prompt_tokens + 0.5 * o), w.first_seen, i))
        late.sort()
        rest.sort()
        return [i for _, i in late] + [x[2] for x in rest]

    def stats(self):
        return {"mean_out_by_bucket": {b: round(self.sum[b] / self.cnt[b]) for b in self.sum},
                "n_by_bucket": dict(self.cnt),
                "max_overtakes": self.max_ov}
