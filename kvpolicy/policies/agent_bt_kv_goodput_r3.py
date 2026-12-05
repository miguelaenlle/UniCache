"""Output blocks first, then recency boosted by reuse count; deeper blocks first on ties."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 300000.0  # each doubling of hits buys this much extra lifetime
DEPTH_MS = 1.0           # tiny: within a request, tail goes before head
GHOST_MAX = 200000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.ghost = {}   # hashes of evicted prompt blocks, oldest first
        self.st = {"hits": 0, "hit_sess_none": 0, "hit_hits0": 0, "hit_hits1": 0, "hit_hitsN": 0,
                   "gap_lt10s": 0, "gap_10_60s": 0, "gap_60_300s": 0, "gap_gt300s": 0,
                   "hit_depth_lt8": 0, "hit_depth_8_64": 0, "hit_depth_gt64": 0,
                   "cached": 0, "cached_output": 0, "p_sess_none": 0, "p_sess": 0,
                   "recached": 0, "recached_d_lt64": 0, "recached_d_ge64": 0,
                   "evicted_hits0": 0, "evicted_hitsN": 0}

    def on_cached(self, block, now):
        st = self.st
        st["cached"] += 1
        if block.is_output:
            st["cached_output"] += 1
            return
        st["p_sess_none" if block.session is None else "p_sess"] += 1
        if block.hash in self.ghost:
            st["recached"] += 1
            st["recached_d_lt64" if block.depth < 64 else "recached_d_ge64"] += 1

    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        return now + HIT_BONUS_MS * math.log2(1 + block.hits) - DEPTH_MS * block.depth

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        st = self.st
        st["hits"] += 1
        if block.idle_since is not None:
            g = now - block.idle_since
            st["gap_lt10s" if g < 1e4 else "gap_10_60s" if g < 6e4 else
               "gap_60_300s" if g < 3e5 else "gap_gt300s"] += 1
        d = block.depth
        st["hit_depth_lt8" if d < 8 else "hit_depth_8_64" if d < 64 else "hit_depth_gt64"] += 1
        if block.session is None:
            st["hit_sess_none"] += 1
        h = block.hits
        st["hit_hits0" if h == 0 else "hit_hits1" if h == 1 else "hit_hitsN"] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.st["evicted_hits0" if block.hits == 0 else "evicted_hitsN"] += 1
        self.idle.pop(block.id, None)
        if not block.is_output:
            g = self.ghost
            g[block.hash] = None
            if len(g) > GHOST_MAX:
                del g[next(iter(g))]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return dict(self.st)
