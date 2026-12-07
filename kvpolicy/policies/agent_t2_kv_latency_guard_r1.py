"""Session-aware LRU.

Each idle block gets a key fixed when it turns idle: the time it turned idle
plus a bonus (ms) reflecting how likely it is to be reused. The smallest key
is evicted first. Output blocks are never reused, so they go first.
"""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> set of request ids seen
        self.sess_last = {}  # session -> time of last new request
        self.gaps = []
        self.turns_bonus = 60000.0  # ms bonus for blocks of multi-turn sessions
        self.hit_bonus = 60000.0    # ms per doubling of the block's hit count
        self.n_hits_idle = 0
        self.n_hits = 0

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        if block.request not in reqs:
            reqs.add(block.request)
            last = self.sess_last.get(s)
            if last is not None and len(self.gaps) < 5000:
                self.gaps.append(now - last)
            self.sess_last[s] = now

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        s = block.session
        if s is not None:
            k += self.turns_bonus * math.log2(len(self.sess_reqs.get(s, ())) or 1)
        if block.hits:
            k += self.hit_bonus * math.log2(1 + block.hits)
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hits += 1
        if was_idle:
            self.n_hits_idle += 1
        self.idle.pop(block.id, None)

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

    def stats(self):
        g = sorted(self.gaps)
        q = lambda p: g[int(p * (len(g) - 1))] if g else None
        turns = sorted(len(r) for r in self.sess_reqs.values())
        t = lambda p: turns[int(p * (len(turns) - 1))] if turns else None
        return {
            "sessions": len(self.sess_reqs),
            "gap_p10": q(0.1), "gap_p50": q(0.5), "gap_p90": q(0.9), "gap_p99": q(0.99),
            "turns_p50": t(0.5), "turns_p90": t(0.9), "turns_max": t(1.0),
            "hits": self.n_hits, "hits_idle": self.n_hits_idle,
        }
