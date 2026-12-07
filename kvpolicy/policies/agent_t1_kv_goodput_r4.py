"""Output blocks first (never reused); then prompt blocks least recently
idle first, with blocks of sessions seen only once treated as SINGLE_MS older."""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

SINGLE_MS = 1e12
BETA = 0.5
GAP_CAP = 120000.0
DEFAULT_GAP = 10000.0
ALPHA = 0.5


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}            # insertion-ordered
        self.heap = []           # (key, seq, id, stamp)
        self.idle = {}           # id -> stamp of the live heap entry
        self.seq = 0
        self.turns = Counter()
        self.reqs = set()
        self.gap = {}
        self.last_end = {}
        self.st = {"start": {}, "prev": {}, "ratio": Counter(), "gapb": Counter(),
                   "len": Counter()}

    def stats(self):
        st = self.st
        return {"ratio_log2_plus10": dict(st["ratio"]), "gap5s": dict(st["gapb"]),
                "newdepth32": dict(st["len"]),
                "final_turns": dict(Counter(min(t, 60) for t in self.turns.values()))}

    def on_cached(self, block, now):
        r = block.request
        if r not in self.reqs:
            self.reqs.add(r)
            s = block.session
            if s is not None:
                self.turns[s] += 1
                st = self.st
                if s in st["start"]:
                    g = now - st["start"][s]
                    p = st["prev"].get(s)
                    if p:
                        ratio = g / max(p, 1.0)
                        st["ratio"][min(int(math.log2(max(ratio, 1e-3)) + 10), 20)] += 1
                    st["prev"][s] = g
                    st["gapb"][min(int(g / 5000), 30)] += 1
                    st["len"][min(block.depth // 32, 30)] += 1
                st["start"][s] = now
                end = self.last_end.get(s)
                if end is not None:
                    g = max(now - end, 0.0)
                    old = self.gap.get(s)
                    self.gap[s] = g if old is None else old + ALPHA * (g - old)

    def key(self, block, now):
        if block.hits == 0 and self.turns[block.session] <= 1:
            return now - SINGLE_MS
        g = self.gap.get(block.session, DEFAULT_GAP)
        return now - BETA * min(g, GAP_CAP)

    def on_idle(self, block, now):
        if block.depth > 8 and block.session is not None:
            self.last_end[block.session] = now
        if block.is_output:
            self.out[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def drop(self, bid):
        self.out.pop(bid, None)
        self.idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self.drop(block.id)

    def on_evicted(self, block, now):
        self.drop(block.id)

    def select_victims(self, n, now):
        v = []
        for bid in self.out:
            if len(v) >= n:
                return v
            v.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                v.append(bid)
        return v
