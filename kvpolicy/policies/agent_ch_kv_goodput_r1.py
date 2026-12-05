"""Class-ordered LRU.

Measured on the traffic: only blocks computed by long prompts are ever reused;
short prompts and generated tokens never are. So evict, in order: output
blocks, blocks of short prompts, never-hit blocks of long prompts, then
blocks that have been hit. LRU (tail before head) inside each class.
"""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

SHORT = 40 # prompts with fewer blocks than this are not expected to be reused
HIT_MS = 40000  # each past hit counts as this much extra recency
NEW_MS = 0  # bonus for unhit blocks of a prompt that shared no cached prefix


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}      # id -> stamp of the live heap entry
        self.req_len = {}   # request -> blocks cached so far
        self.seq = 0
        self.ev = Counter()
        self.gone = {}
        self.req_start = {}
        self.ev2 = Counter()
        self.hit_at = Counter()
        self.idle_at = Counter()
        self.hgap = Counter()
        self.rec = Counter()
        self.rec_gap = Counter()

    def on_cached(self, block, now):
        e = self.gone.pop(block.hash, None)
        if e is not None:
            self.rec[(e[0], e[1])] += 1
            g = 1
            while g < (now - e[2]) / 1000:
                g *= 2
            self.rec_gap[g] += 1
        r = block.request
        d = block.depth + 1
        if d > self.req_len.get(r, 0):
            self.req_len[r] = d
        if r not in self.req_start:
            self.req_start[r] = block.depth

    def cls(self, block):
        if block.is_output:
            return 0
        if self.req_len.get(block.request, 0) < SHORT:
            return 1
        return 3 if block.hits else 2

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        c = self.cls(block)
        if c >= 2:
            self.idle_at[min(block.hits, 8)] += 1
        t = now + HIT_MS * block.hits if c >= 2 else 0
        if c == 2 and self.req_start.get(block.request, 0) == 0:
            t += NEW_MS
        heapq.heappush(self.heap, (min(c, 2), t, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.hit_at[min(block.hits - 1, 8)] += 1
        if block.idle_since is not None and was_idle:
            g = 1
            while g < (now - block.idle_since) / 1000:
                g *= 2
            self.hgap[f"{min(block.hits - 1, 4)}/{g}"] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        c = self.cls(block)
        self.ev[c] += 1
        tag = min(block.hits, 4)
        if c == 2:
            r = block.request
            ext = self.req_start.get(r, 0) > 0
            frac = int(4 * block.depth / self.req_len[r])
            tag = f"{'ext' if ext else 'new'}{frac}"
        self.ev2[f"{c}/{tag}"] += 1
        self.gone[block.hash] = (c, tag, now)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"evicted_by_class": dict(self.ev),
                "evicted_class2": dict(sorted(self.ev2.items())),
                "hit_at_prior": dict(sorted(self.hit_at.items())),
                "idle_at_hits": dict(sorted(self.idle_at.items())),
                "hit_gap": dict(sorted(self.hgap.items())),
                "ext_requests": sum(1 for v in self.req_start.values() if v > 0),
                "recomputed_by_class_hits": {f"{a}/{b}": v for (a, b), v in sorted(self.rec.items())},
                "recompute_gap_s": dict(sorted(self.rec_gap.items()))}
