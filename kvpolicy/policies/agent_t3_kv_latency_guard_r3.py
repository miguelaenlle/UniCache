"""Dead blocks first; prompt blocks by recency plus bonuses for likely reuse.

Evicted first, oldest first:
  - generated-token blocks: never reused;
  - orphans: prompt blocks of a session lying deeper than an evicted block of
    the same session. Reuse is by prefix, so they can no longer be reached.
Then a prompt block's key is the time it turned idle plus
  W * log2(1 + hits)   blocks reused before tend to be reused again
  A                    the block was computed by a session's second or later
                       request: sessions that continued once tend to go on
so likely-reused blocks outlive one-off prompts by a bounded amount of time.
"""
import heapq
import math
from itertools import islice

from kvpolicy.api import Policy as Base

W = 15000.0  # extra life per doubling of hits, in blocks computed
A = 7500.0   # extra life for blocks of a session's later requests


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.w = params.get("w", W)
        self.a = params.get("a", A)
        self.out = {}   # idle dead blocks (output, orphan), oldest first
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.clock = 0  # blocks computed so far: ages count cache churn
        self.sreq = {}  # session -> {request: turn index}
        self.later = set()  # prompt blocks computed by a session's later turn
        self.chain = {}  # session -> {depth: [ids of its prompt blocks]}
        self.maxd = {}   # session -> deepest depth in its chain
        self.orphan = set()  # dead prompt blocks still held by a request
        self.n_orphan = self.n_orphan_hit = 0

    def on_cached(self, block, now):
        self.clock += 1
        s = block.session
        if block.is_output or s is None:
            return
        reqs = self.sreq.setdefault(s, {})
        reqs.setdefault(block.request, len(reqs))
        if reqs[block.request] >= 1:
            self.later.add(block.id)
        self.chain.setdefault(s, {}).setdefault(block.depth, []).append(block.id)
        if block.depth > self.maxd.get(s, -1):
            self.maxd[s] = block.depth

    def on_idle(self, block, now):
        if block.is_output or block.id in self.orphan:
            self.out[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = self.clock + self.w * math.log2(1 + block.hits)
        if block.id in self.later:
            key += self.a
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if block.id in self.orphan:
            self.n_orphan_hit += 1
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        bid = block.id
        self.out.pop(bid, None)
        self.idle.pop(bid, None)
        self.later.discard(bid)
        self.orphan.discard(bid)
        s = block.session
        chain = self.chain.get(s)
        if block.is_output or not chain:
            return
        d = block.depth
        ids = chain.get(d)
        if not ids or bid not in ids:
            return
        ids.remove(bid)
        if ids:
            return  # another branch still reaches this depth
        del chain[d]
        top = self.maxd[s]
        if d < top:
            # everything deeper in this session is now unreachable
            for k in range(d + 1, top + 1):
                for oid in chain.pop(k, ()):
                    self.n_orphan += 1
                    if oid in self.idle:
                        del self.idle[oid]
                        self.out[oid] = None
                    else:
                        self.orphan.add(oid)
        self.maxd[s] = d - 1
        while self.maxd[s] >= 0 and self.maxd[s] not in chain:
            self.maxd[s] -= 1
        if not chain:
            del self.chain[s]
            del self.maxd[s]

    def select_victims(self, n, now):
        victims = list(islice(self.out, n))
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"orphaned": self.n_orphan, "orphan_hits": self.n_orphan_hit}
