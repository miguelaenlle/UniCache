"""Evict generated-token blocks first, then LRU. Collect traffic stats."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.c = Counter()
        self.hit_by_prevhits = Counter()
        self.hit_depth = Counter()
        self.gap = Counter()
        self.sess_req = {}
        self.hit_samesess = Counter()
        self.evd = {}
        self.re = Counter()
        self.re_gap = Counter()
        self.re_age = Counter()
        self.ev_age = Counter()
        self.turn_gap = Counter()

    BONUS = 60000.0

    def key(self, block, now):
        if block.is_output:
            return -1e18
        return now + (self.BONUS if block.hits > 0 else 0.0) - self.DEPTH_MS * block.depth

    DEPTH_MS = 250.0

    def on_cached(self, block, now):
        self.c["cached_out" if block.is_output else "cached_prompt"] += 1
        e = self.evd.pop(block.hash, None)
        if e is not None:
            t_ev, h, age, sess = e
            g = (now - t_ev) / 1000
            self.re[("h0" if h == 0 else "h1" if h == 1 else "hN")] += 1
            self.re_gap[0 if g < 1 else 1 if g < 10 else 2 if g < 60 else 3 if g < 300 else 4] += 1
            self.re_age[0 if age < 1 else 1 if age < 10 else 2 if age < 60 else 3 if age < 300 else 4] += 1
            ss = "same" if sess is not None and sess == block.session else "oth"
            self.re[ss] += 1
            self.re[ss + str(0 if g < 10 else 1 if g < 60 else 2 if g < 300 else 3)] += 1
        self._turn(block, now)

    def _turn(self, block, now):
        s = block.session
        r = self.sess_req.get(s)
        if r is None:
            self.sess_req[s] = [block.request, now]
            return
        if r[0] != block.request:
            g = (now - r[1]) / 1000
            self.turn_gap[0 if g < 10 else 1 if g < 30 else 2 if g < 60 else 3 if g < 120 else 4 if g < 300 else 5] += 1
            r[0] = block.request
        r[1] = now

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.c["hit"] += 1
        self.c["hit_out" if block.is_output else "hit_pr"] += 0
        self.c["hit_idle" if was_idle else "hit_busy"] += 1
        self.hit_by_prevhits[min(block.hits, 10)] += 1
        d = block.depth
        self.hit_depth[0 if d < 1 else 1 if d < 8 else 2 if d < 64 else 3 if d < 256 else 4] += 1
        if was_idle and block.idle_since is not None:
            g = (now - block.idle_since) / 1000
            self.gap[0 if g < 1 else 1 if g < 10 else 2 if g < 60 else 3 if g < 300 else 4] += 1
        if block.is_output:
            self.c["hit_out"] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.c["ev_hits0" if block.hits == 0 else "ev_hitsN"] += 1
        if not block.is_output:
            age = (now - block.idle_since) / 1000 if block.idle_since is not None else -1
            self.evd[block.hash] = (now, block.hits, age, block.session)
            a = age
            self.ev_age[0 if a < 1 else 1 if a < 10 else 2 if a < 60 else 3 if a < 300 else 4] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"c": dict(self.c), "prevhits": dict(self.hit_by_prevhits),
                "depth": dict(self.hit_depth), "gap_s": dict(self.gap),
                "re": dict(self.re), "re_gap": dict(self.re_gap),
                "re_age": dict(self.re_age), "ev_age": dict(self.ev_age),
                "turn_gap": dict(self.turn_gap), "nsess": len(self.sess_req)}
