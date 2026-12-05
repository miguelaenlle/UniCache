"""Learned-value LRU.

Each idle block falls into a class (output or not, how many requests its
session has sent, how often the block was reused, depth). For every class we
learn online how often an idle block of that class is wanted again: it is hit
while cached, or its hash is computed again after we evicted it (a miss that
would have been a hit). Counting the second case keeps the estimate from
fulfilling itself. A block's key is its idle time shifted by C * ln(p).
"""
import math
from collections import Counter

from kvpolicy.policies._heap import HeapPolicy

C_MS = 30_000.0
MAX_GHOSTS = 200_000


def hbucket(h):
    return 0 if h == 0 else 1 if h == 1 else 2


def dbucket(d):
    return 0 if d < 2 else 1 if d < 16 else 2


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.sess_req = {}
        self.sess_n = Counter()
        self.cls = {}          # block id -> class while idle
        self.ghost = {}        # evicted hash -> (class, idle_since)
        self.succ = Counter()
        self.fail = Counter()
        self.gap = Counter()
        self.c = Counter()
        self.prev_t = self.prev_d = self.prev_k = None

    def classify(self, block):
        if block.is_output:
            return -1
        n = self.sess_n[block.session]
        return (min(n, 3) * 3 + hbucket(block.hits)) * 3 + dbucket(block.depth)

    def key(self, block, now):
        c = self.classify(block)
        self.cls[block.id] = c
        s, f = self.succ[c], self.fail[c]
        p = (s + 0.5) / (s + f + 1.0)
        k = now + C_MS * math.log(p)
        if not block.is_output:
            # Blocks of a request turn idle tail first: a parent must not
            # leave before its child, or the child becomes unreachable.
            if self.prev_t == now and self.prev_d == block.depth + 1 and self.prev_k > k:
                k = self.prev_k
            self.prev_t, self.prev_d, self.prev_k = now, block.depth, k
        return k

    def on_cached(self, block, now):
        s = block.session
        if self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_n[s] += 1
        g = self.ghost.pop(block.hash, None)
        if g is not None:
            c = g[0]
            self.fail[c] -= 1
            self.succ[c] += 1
            self.gap[c] += now - g[1]
            self.c["ghost_hits"] += 1

    def on_hit(self, block, now, was_idle):
        super().on_hit(block, now, was_idle)
        c = self.cls.pop(block.id, None)
        if c is not None:
            self.succ[c] += 1
            self.gap[c] += now - block.idle_since

    def on_evicted(self, block, now):
        super().on_evicted(block, now)
        c = self.cls.pop(block.id, None)
        if c is not None:
            self.fail[c] += 1
            if not block.is_output:
                if len(self.ghost) >= MAX_GHOSTS:
                    self.ghost.clear()
                self.ghost[block.hash] = (c, block.idle_since)

    def stats(self):
        out = dict(self.c)
        for c in set(self.succ) | set(self.fail):
            s, f = self.succ[c], self.fail[c]
            out["c%s" % (c,)] = "%d/%d gap %.0fs" % (
                s, s + f, self.gap[c] / max(s, 1) / 1000)
        return out
