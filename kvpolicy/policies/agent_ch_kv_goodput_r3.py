"""Class-then-LRU eviction.

Classes, evicted lowest first:
  0  generated-token blocks (never reused here)
  1  never-hit prompt blocks of short prompts
  2  never-hit prompt blocks of long prompts
  3  prompt blocks that have been reused (recency plus a bonus per hit)
Within a class, oldest idle first, deepest first (keeps prefixes intact).
"""
import math
from collections import defaultdict

from kvpolicy.policies._heap import HeapPolicy

HIT_BONUS_MS = 5000.0
REUSED_BONUS_MS = 20000.0
HIT_CAP = 20
SHORT_BLOCKS = 256


def bucket(d):
    if d < 32:
        return "r<32"
    if d < 128:
        return "r<128"
    if d < 256:
        return "r<256"
    return "r>=256"


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.req_len = {}  # request -> deepest prompt block seen + 1
        self.s = defaultdict(int)
        self.ev = {}

    def key(self, block, now):
        if block.is_output:
            return (0, 0, now, 0)
        if not block.hits and self.req_len.get(block.request, 0) < SHORT_BLOCKS:
            return (1, 0, now, -block.depth)
        h = block.hits
        return (2, 0, now + HIT_BONUS_MS * min(h, HIT_CAP) + (REUSED_BONUS_MS if h else 0), -block.depth)

    def on_hit(self, block, now, was_idle):
        super().on_hit(block, now, was_idle)
        L = self.req_len.get(block.request, 1)
        self.s["hit_frac %d" % int(10 * block.depth / L)] += 1
        self.s["hit_n %d" % min(block.hits, 10)] += 1
        if was_idle and block.depth == 0:
            g = now - block.idle_since
            gb = "<5s" if g < 5000 else "<20s" if g < 20000 else "<60s" if g < 60000 else "<180s" if g < 180000 else ">=180s"
            self.s["gap h%d %s" % (min(block.hits - 1, 4), gb)] += 1
        if block.depth == 0 and block.hits == 1:
            self.s["distinct_reused_prefixes"] += 1

    def on_evicted(self, block, now):
        super().on_evicted(block, now)
        if not block.is_output and self.req_len.get(block.request, 0) >= SHORT_BLOCKS:
            self.ev[block.hash] = block.hits
            self.s["ev_long h%d" % min(block.hits, 3)] += 1

    def on_cached(self, block, now):
        if not block.is_output:
            r = block.request
            if block.depth == 0:
                self.s["depth0_cached"] += 1
            if block.depth >= self.req_len.get(r, 0):
                self.req_len[r] = block.depth + 1
            h = self.ev.pop(block.hash, None)
            if h is not None:
                self.s["recache h%d" % min(h, 3)] += 1

    def stats(self):
        out = dict(self.s)
        c = defaultdict(int)
        for v in self.req_len.values():
            c["reqs " + bucket(v - 1)] += 1
        out.update(c)
        return out
