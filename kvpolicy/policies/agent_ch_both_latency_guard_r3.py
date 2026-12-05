"""Joint policy.

Eviction, in tiers: generated-token blocks (never reused), then blocks of short
prompts (no shared prefix in this traffic), then long-prompt blocks never hit,
then blocks that were hit, fewest hits first.
Admission: shortest uncomputed prompt first, with an age guard so long prompts
are not starved."""
import heapq
import math
from collections import Counter
from itertools import islice

from kvpolicy.api import Policy as Base

SHORT_BLOCKS = 32  # prompts under 512 tokens: their blocks are never hit
AGE_MS = 5000.0  # waited this long: admitted in arrival order, ahead of the rest
SHORT_FIRST = 512  # ...except prompts this short, which always go first
HIT_W = 3.0  # weight of one hit against LFU aging


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        # idle blocks by tier, each insertion-ordered (oldest idle first):
        # 0 generated tokens, 1 short prompts, 2 long prompt never hit
        self.tiers = [{}, {}, {}]
        self.tier_of = {}  # idle block id -> tier (3: in the heap)
        self.heap = []  # tier 3: (hits, seq, id, stamp)
        self.seq = 0
        self.req_depth = {}  # request -> deepest prompt block cached
        self.ev = Counter()
        self.passes = Counter()
        self.age = 0.0  # LFU aging: key of the last block evicted from the heap

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.depth > self.req_depth.get(block.request, -1):
            self.req_depth[block.request] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            t = 0
        elif self.req_depth.get(block.request, 0) < SHORT_BLOCKS:
            t = 1
        elif block.hits == 0:
            t = 2
        else:
            self.seq += 1
            heapq.heappush(self.heap, (self.age + HIT_W * math.log1p(block.hits), self.seq, block.id, block.stamp))
            self.tier_of[block.id] = (3, block.stamp)
            return
        self.tiers[t][block.id] = None
        self.tier_of[block.id] = (t, 0)

    def _drop(self, block):
        e = self.tier_of.pop(block.id, None)
        if e is not None and e[0] < 3:
            self.tiers[e[0]].pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)

    def select_victims(self, n, now):
        v = []
        for t, tier in enumerate(self.tiers):
            if len(v) >= n:
                return v
            k = len(v)
            v.extend(islice(tier, n - k))
            self.ev[t] += len(v) - k
        heap, tier_of = self.heap, self.tier_of
        while heap and len(v) < n:
            key, _, bid, stamp = heapq.heappop(heap)
            if tier_of.get(bid) == (3, stamp):
                self.age = key
                del tier_of[bid]  # not chosen twice
                v.append(bid)
                self.ev[3] += 1
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if waiting:
            self.passes["full" if running >= 32 else "room"] += 1
            self.passes["preempted"] += sum(1 for w in waiting if w.preempted)
            self.passes["aged"] += sum(1 for w in waiting if now - w.first_seen >= AGE_MS)
        short = []
        old = []
        rest = []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen >= AGE_MS:
                old.append(i)
            elif w.prompt_tokens < SHORT_FIRST:
                short.append(i)
            else:
                rest.append(i)
        short.sort(key=lambda i: waiting[i].prompt_tokens)
        rest.sort(key=lambda i: waiting[i].prompt_tokens - waiting[i].computed_tokens)
        return short + old + rest

    def stats(self):
        return {"evictions": dict(self.ev), "passes": dict(self.passes)}
