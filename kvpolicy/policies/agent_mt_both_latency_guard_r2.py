"""Joint policy.

Eviction: output blocks first (never reused), then by a key fixed when the
block turns idle: the time it turned idle, minus a penalty if its prefix hash
has never been reused, plus a bonus that grows with how often it has been
reused (counts survive eviction). Hot shared prefixes outlive one-off prompts.

Admission: least estimated prefill work first, with aging so long prompts are
not starved. Work is the prompt length discounted by the cache-hit fraction
learned for similar requests (same prompt-length bucket, and whether the
session was seen before), measured from the depth of the first block each
admitted request had to compute.
"""
import heapq
import math

from kvpolicy.api import Policy as Base

W_FREQ = 60000.0        # ms of extra life per doubling of reuse count
COLD_PENALTY = 60000.0  # ms: never-reused blocks go before reused ones
HALF_LIFE = 120000.0    # ms: reuse counts halve over this long
AGE_TOK_PER_MS = 1.0 # tokens of priority gained per ms waited
HIT_COST = 0.1          # a cached prompt token costs this much of a computed one
BUCKET = 512            # prompt-length bucket for the learned hit fraction
EMA = 0.3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}     # id -> stamp of the live heap entry
        self.seq = 0
        self.freq = {}     # prefix hash -> times reused, survives eviction
        self.pending = {}  # request -> (bucket key, prompt tokens) until its hit length is seen
        self.hitfrac = {}  # prompt-length bucket -> EMA of cached fraction
        self.learned = 0
        self.idle_hist = {}
        self.pre_seen = set()

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        e = self.freq.get(block.hash)
        if e is None:
            return now - COLD_PENALTY
        f = e[0] * 0.5 ** ((now - e[1]) / HALF_LIFE)
        return now + W_FREQ * math.log2(1 + f)

    def on_cached(self, block, now):
        if block.is_output:
            return
        p = self.pending.pop(block.request, None)
        if p is not None:
            k, n = p
            f = min(1.0, block.depth * self.block_size / n)
            old = self.hitfrac.get(k)
            self.hitfrac[k] = f if old is None else old + EMA * (f - old)
            self.learned += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        h = block.hash
        e = self.freq.get(h)
        if e is None:
            self.freq[h] = [1.0, now]
        else:
            e[0] = e[0] * 0.5 ** ((now - e[1]) / HALF_LIFE) + 1.0
            e[1] = now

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

    # ---- queue ----
    def order(self, waiting, running, now):
        pending = self.pending
        b = min(len(self.idle) // 1000, 13)
        self.idle_hist[b] = self.idle_hist.get(b, 0) + 1
        for w in waiting:
            if w.preempted and w.request not in self.pre_seen:
                self.pre_seen.add(w.request)
            if w.first_seen == now and w.request not in pending:
                p = w.prompt_tokens
                pending[w.request] = (p // BUCKET, p)
        if len(pending) > 4096:  # drop requests that never computed a block
            for r in list(pending)[:2048]:
                del pending[r]
        if len(waiting) < 2:
            return list(range(len(waiting)))
        hf = self.hitfrac
        miss = 1.0 - HIT_COST

        def work(i):
            w = waiting[i]
            p = w.prompt_tokens
            f = hf.get(p // BUCKET, 0.4)
            return (not w.preempted,
                    p * (1.0 - miss * f) - AGE_TOK_PER_MS * (now - w.first_seen))

        return sorted(range(len(waiting)), key=work)

    def stats(self):
        return {"hashes": len(self.freq), "learned": self.learned,
                "preempted": len(self.pre_seen), "idle_k_at_order": self.idle_hist}
