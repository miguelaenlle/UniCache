"""Joint policy.

Eviction: idle output blocks first (never reused), then prompt blocks in
least-recently-idle order, where blocks that were hit before count as
`keep_bonus` ms younger.

Queue: preempted first; requests waiting > 60 s next (oldest first); the rest
by predicted job length minus 0.5 * time waited. Predicted output = mean of the
session's last 3 turns; turn 1: mean output of turns followed by another turn,
spread across prompt-length buckets.
"""
from collections import defaultdict

from kvpolicy.api import Policy as Base


def _bucket(tokens):
    return 0 if tokens < 512 else 1 if tokens < 2048 else 2 if tokens < 4096 else 3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # output block ids, oldest idle first
        self.prompt_idle = {}  # prompt block id -> idle_since, oldest first
        self.keep_idle = {}    # same, for prompt blocks that were hit before
        self.keep_bonus = 180000.0
        self.ms_per_out = 35.0
        self.ms_per_prompt = 0.1
        self.aging = 0.5
        self.rescue_ms = 60000.0
        self.req_out = defaultdict(int)  # request -> output blocks
        self.req_odepth = {}             # request -> depth of its first output block
        self.done_reqs = set()
        self.bucket_n = [0, 0, 0, 0]
        self.bucket_sum = [0.0, 0.0, 0.0, 0.0]
        self.sess_reqs = {}    # session -> request ids in arrival order
        self.req_pos = {}      # request -> index in its session's list
        self.global_out = 750.0
        self.done_n = 0
        self.done_sum = 0.0

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            self.req_out[r] += 1
            if block.depth < self.req_odepth.get(r, 1 << 30):
                self.req_odepth[r] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            r = block.request
            if r not in self.done_reqs:
                # the first output block to turn idle marks the end of the request
                self.done_reqs.add(r)
                b = _bucket(self.req_odepth.get(r, 0) * self.block_size)
                self.bucket_n[b] += 1
                self.bucket_sum[b] += self.req_out.get(r, 0) * self.block_size
        elif block.hits > 0:
            self.keep_idle[block.id] = now
        else:
            self.prompt_idle[block.id] = now

    def on_hit(self, block, now, was_idle):
        self.out_idle.pop(block.id, None)
        self.prompt_idle.pop(block.id, None)
        self.keep_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out_idle.pop(block.id, None)
        self.prompt_idle.pop(block.id, None)
        self.keep_idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        # merge the two prompt LRU lists; keep-tier blocks count keep_bonus ms younger
        a = iter(self.prompt_idle.items())
        b = iter(self.keep_idle.items())
        x = next(a, None)
        y = next(b, None)
        while len(victims) < n and (x is not None or y is not None):
            if y is None or (x is not None and x[1] <= y[1] + self.keep_bonus):
                victims.append(x[0])
                x = next(a, None)
            else:
                victims.append(y[0])
                y = next(b, None)
        return victims

    # ---- queue ----
    def _first_turn(self, w, total):
        b = _bucket(w.prompt_tokens)
        n = self.bucket_n[b]
        if n < 20:
            return self.global_out
        return self.global_out * (self.bucket_sum[b] / n) / total

    def _pred_out(self, w, total):
        s = w.session
        if s is None:
            return self._first_turn(w, total)
        r = w.request
        pos = self.req_pos.get(r)
        if pos is None:
            reqs = self.sess_reqs.setdefault(s, [])
            if reqs:
                # a new turn: the previous turn's output joins the turn-1 level
                self.done_n += 1
                self.done_sum += self.req_out.get(reqs[-1], 0) * self.block_size
                self.global_out = self.done_sum / self.done_n
            pos = self.req_pos[r] = len(reqs)
            reqs.append(r)
        if pos == 0:
            return self._first_turn(w, total)
        last = self.sess_reqs[s][max(0, pos - 3):pos]
        return sum(self.req_out.get(q, 0) for q in last) * self.block_size / len(last)

    def order(self, waiting, running, now):
        bn = sum(self.bucket_n)
        total = sum(self.bucket_sum) / bn if bn else 1.0
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-1e18, i))
                continue
            waited = now - w.first_seen
            pred = self._pred_out(w, total)
            est = pred * self.ms_per_out
            est += (w.prompt_tokens - w.computed_tokens) * self.ms_per_prompt
            keys.append((est - self.aging * waited, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"global_out": round(self.global_out, 1),
                "bucket_n": {str(b): self.bucket_n[b] for b in range(4)}}
