"""Joint eviction + admission policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by a
key fixed when they turn idle: idle time plus a bonus for blocks that have
been reused before (shared prefixes).

Admission: smallest predicted cost first, where cost ~ decode time x KV held.
Output length is learned online from the output blocks each finished request
cached, grouped by prompt-length bin and turn number. Requests that have
waited longer than `starve_ms` go first, oldest first, to bound the tail."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

ITL_MS = 19.0
PREFILL_MS_PER_TOK = 0.12


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.starve_ms = params.get("starve_ms", 400000.0)
        self.sess_bonus = params.get("sess_bonus", 240000.0)
        self.out_w = params.get("out_w", 0.5)
        self.hit_bonus = params.get("hit_bonus", 60000.0)
        self.fit_first = params.get("fit_first", True)
        self.reserve = params.get("reserve", 0)
        self.n_cached = 0
        self.idle_out = {}       # insertion-ordered: oldest idle first
        self.heap = []
        self.idle = {}           # id -> stamp of the live heap entry
        self.seq = 0
        self.feat = {}           # request -> feature key
        self.out_blocks = defaultdict(int)
        self.done = set()
        self.sess_turn = defaultdict(int)
        self.sum = defaultdict(float)
        self.cnt = defaultdict(int)

    # ---- cache ----
    def on_cached(self, block, now):
        self.n_cached += 1
        if block.is_output:
            self.out_blocks[block.request] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            r = block.request
            if r not in self.done:
                self.done.add(r)
                f = self.feat.get(r)
                if f is not None:
                    o = self.out_blocks.pop(r, 0) * self.block_size
                    self.sum[f] += o
                    self.cnt[f] += 1
                    self.sum[f[1]] += o
                    self.cnt[f[1]] += 1
        else:
            self.seq += 1
            self.idle[block.id] = block.stamp
            k = now + self.hit_bonus * math.log2(1 + block.hits)
            if block.session is not None and self.sess_turn.get(block.session, 0) >= 2:
                k += self.sess_bonus  # sessions past turn 1 usually continue
            heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.n_cached -= 1
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def predict(self, f):
        s, c = self.sum, self.cnt
        prior = (s[f[1]] + 2000.0 * 5) / (c[f[1]] + 5)
        return (s[f] + prior * 5) / (c[f] + 5)

    def order(self, waiting, running, now):
        if len(waiting) <= 1:
            for w in waiting:
                self._feat(w)
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            f = self._feat(w)
            if w.preempted or now - w.first_seen > self.starve_ms:
                k = -1e18 + w.first_seen
            else:
                o = self.predict(f)
                k = (o * ITL_MS + w.prompt_tokens * PREFILL_MS_PER_TOK) * (w.prompt_tokens + self.out_w * o)
            keys.append((k, i))
        keys.sort()
        if not self.fit_first:
            return [i for _, i in keys]
        # Requests that seem to fit go first, so one big request at the head
        # does not block smaller ones behind it (starved ones keep the head).
        free = self.capacity_blocks - self.n_cached + len(self.idle) + len(self.idle_out)
        bs = self.block_size
        fit, rest = [], []
        for k, i in keys:
            w = waiting[i]
            need = (w.prompt_tokens + bs - 1) // bs + 1
            if k < -1e17:
                fit.append(i)
                free -= need
            elif need <= free - self.reserve:
                fit.append(i)
                free -= need
            else:
                rest.append(i)
        if self.reserve:
            return fit
        return fit + rest

    def _feat(self, w):
        f = self.feat.get(w.request)
        if f is None:
            if w.session is not None:
                self.sess_turn[w.session] += 1
                t = self.sess_turn[w.session]
            else:
                t = 1
            tc = 0 if t == 1 else 1 if t <= 5 else 2
            b = min(int(math.log2(max(w.prompt_tokens, 128))), 14)
            f = (b, tc)
            self.feat[w.request] = f
        return f

    def stats(self):
        return {"pred": {str(k): [self.cnt[k], round(self.sum[k] / self.cnt[k])]
                         for k in self.cnt if self.cnt[k]}}
