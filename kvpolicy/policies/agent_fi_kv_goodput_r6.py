"""Session-aware eviction.

Almost all recomputation is a session's next turn re-reading its own earlier
prompt, ~15 s later, and the cache holds only ~15 such contexts. LRU thrashes.
Instead, rank sessions by expected value of keeping them (probability the
session returns / expected time until it does) and evict the least valuable
session's blocks, deepest first, so what remains is still a usable prefix.
Generated-token blocks are never reused and go first.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


def q(xs, qs=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)):
    xs = sorted(xs)
    return [round(xs[int(len(xs) * p)]) for p in qs] if xs else []


class Sess:
    __slots__ = ("heap", "last_idle", "waiting", "gap", "nreq", "last_req",
                 "maxdepth", "nidle")

    def __init__(self):
        self.heap = []
        self.last_idle = 0.0
        self.waiting = False
        self.gap = None
        self.nreq = 0
        self.last_req = None
        self.maxdepth = 0
        self.nidle = 0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}
        self.idle = {}  # id -> (stamp, session key)
        self.sess = defaultdict(Sess)
        self.active = set()  # session keys with idle blocks
        self.seq = 0
        self.prior_gap = 15000.0
        self.gaps = []
        self.c = defaultdict(int)
        self.bonus_multi = 5100.0
        self.bonus_big = 0.0
        self.bonus_small = -5000.0
        self.first_depth = {}

    @staticmethod
    def skey(block):
        return block.session if block.session is not None else ("r", block.request)

    def touch(self, block, now):
        s = self.sess[self.skey(block)]
        if s.waiting:
            s.waiting = False
            g = now - s.last_idle
            self.gaps.append(g)
            s.gap = g if s.gap is None else 0.5 * s.gap + 0.5 * g
            self.prior_gap = 0.98 * self.prior_gap + 0.02 * g
        return s

    def on_cached(self, block, now):
        if block.is_output:
            return
        s = self.touch(block, now)
        if block.request != s.last_req:
            s.last_req = block.request
            s.nreq += 1
            s.maxdepth = 0
        if block.depth > s.maxdepth:
            s.maxdepth = block.depth
            if s.nreq == 1:
                self.first_depth[self.skey(block)] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        k = self.skey(block)
        s = self.sess[k]
        s.last_idle = now
        s.waiting = True
        self.seq += 1
        heapq.heappush(s.heap, (-block.depth, self.seq, block.id, block.stamp))
        self.idle[block.id] = (block.stamp, k)
        s.nidle += 1
        self.active.add(k)

    def drop(self, bid):
        e = self.idle.pop(bid, None)
        if e is not None:
            self.sess[e[1]].nidle -= 1

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.drop(block.id)
        if not block.is_output:
            self.touch(block, now)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.drop(block.id)

    def value(self, s, now):
        if not s.waiting:
            return -1.0  # idle blocks the running turn did not reuse
        # first turns of 200-500 blocks almost always come back, longer ones
        # about a third of the time, shorter ones almost never
        if s.nreq >= 2:
            b = self.bonus_multi
        elif s.maxdepth < 200:
            b = self.bonus_small
        elif s.maxdepth < 500:
            b = self.bonus_multi
        else:
            b = self.bonus_big
        return s.last_idle + b

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        ranked = []
        for k in list(self.active):
            s = self.sess[k]
            if s.nidle <= 0:
                self.active.discard(k)
                s.heap = []
                continue
            ranked.append((self.value(s, now), k))
        ranked.sort()
        idle = self.idle
        for _, k in ranked:
            s = self.sess[k]
            heap = s.heap
            while heap and len(victims) < n:
                _, _, bid, stamp = heapq.heappop(heap)
                e = idle.get(bid)
                if e is not None and e[0] == stamp:
                    del idle[bid]
                    s.nidle -= 1
                    victims.append(bid)
            if len(victims) >= n:
                break
        return victims

    def stats(self):
        d = dict(self.c)
        d["gaps"] = q(self.gaps)
        d["prior_gap"] = round(self.prior_gap)
        tab = defaultdict(lambda: [0, 0])
        for k, fd in self.first_depth.items():
            b = 0 if fd < 50 else 1 if fd < 200 else 2 if fd < 500 else 3
            tab[b][0] += 1
            tab[b][1] += self.sess[k].nreq >= 2
        d["first_depth_bucket_n_multi"] = {str(b): v for b, v in sorted(tab.items())}
        return d
