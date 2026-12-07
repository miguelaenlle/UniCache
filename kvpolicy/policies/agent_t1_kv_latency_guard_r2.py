"""Output blocks first, then prompt blocks by idle time, weighted by output length.

Generated-token blocks are never reused by a later prompt, so they go first.

Measured on the traffic: after a request that generated two or more output
blocks (32+ tokens), its session takes a median 55-130 s to come back; after a
shorter answer, about 12 s. So the prompt blocks released by a long-answer
request wait in a "slow" LRU queue whose idle time counts W_SLOW times over.
A victim is the queue head with the largest (now - idle_since) * weight.
"""
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    W_SLOW = 6.0
    OUT_SLOW = 2     # output blocks at which a release counts as slow

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}    # idle output blocks, oldest first
        self.fast = {}   # id -> idle time, oldest first
        self.slow = {}
        self.req_out = defaultdict(int)  # session -> output blocks of its latest request
        self.cur = {}    # session -> its latest request seen in on_cached
        self.rel = {}    # session -> (time, slow?) of its latest release

    def on_cached(self, block, now):
        if block.is_output:
            self.req_out[block.session] += 1
        if self.cur.get(block.session) != block.request:
            self.cur[block.session] = block.request
            self.req_out[block.session] = int(block.is_output)

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        s = block.session
        r = self.rel.get(s)
        if r is None or r[0] != now:
            slow = self.req_out.get(s, 0) >= self.OUT_SLOW
            r = self.rel[s] = (now, slow)
        (self.slow if r[1] else self.fast)[block.id] = now

    def drop(self, bid):
        self.out.pop(bid, None)
        self.fast.pop(bid, None)
        self.slow.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self.drop(block.id)

    def on_evicted(self, block, now):
        self.drop(block.id)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        si, fi = iter(self.slow.items()), iter(self.fast.items())
        s, f = next(si, None), next(fi, None)
        ws = self.W_SLOW
        while len(victims) < n and (s or f):
            if s and (not f or (now - s[1]) * ws >= now - f[1]):
                victims.append(s[0])
                s = next(si, None)
            else:
                victims.append(f[0])
                f = next(fi, None)
        return victims
