"""Output blocks first; then LRU with a time bonus for blocks likely to return.

Most sessions are single-turn, but a session that has come back once usually
comes back again, so its blocks get a longer stay, shortened by how long that
session usually takes to come back. Blocks reused while their session had one
request (shared prefixes) get a bonus too. The key is fixed when a block turns
idle, so it is a heap, not a scan.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

MULTI_BONUS = 400000.0   # ms of extra stay for sessions seen 2+ times
SHARED_BONUS = 400000.0  # ms for blocks hit while their session had one request
GAP_WEIGHT = 1.0         # ms of stay lost per ms of the session's usual gap
GAP_CAP = 600000.0
DEPTH_COST = 100.0       # ms of stay lost per block of depth
GAP_ALPHA = 0.5          # EMA weight of the newest gap


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_n = defaultdict(int)
        self.sess_idle = {}  # session -> last time one of its blocks went idle
        self.sess_gap = {}   # session -> EMA of idle-to-next-request gap, ms
        self.seen_req = set()
        self.st = defaultdict(lambda: [0] * 6)
        self.t1len = defaultdict(int)
        self.evh = {}

    def on_cached(self, block, now):
        e = self.evh.pop(block.hash, None)
        if e is not None and e[2] != block.session:
            self.st["n1regret_by_len"][e[0]] += 1
            self.st["n1regret_age_by_len"][e[0]] += (now - e[1]) / 1000
        self._on_cached(block, now)
        if self.sess_n[block.session] == 1 and not block.is_output:
            if block.depth + 1 > self.t1len[block.session]:
                self.t1len[block.session] = block.depth + 1

    def _on_cached(self, block, now):
        r = block.request
        if r not in self.seen_req:
            self.seen_req.add(r)
            s = block.session
            self.sess_n[s] += 1
            last = self.sess_idle.get(s)
            if last is not None:
                g = min(now - last, GAP_CAP)
                old = self.sess_gap.get(s)
                self.sess_gap[s] = g if old is None else old + GAP_ALPHA * (g - old)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        s = block.session
        if self.sess_n[s] >= 2:
            k += (MULTI_BONUS - GAP_WEIGHT * self.sess_gap.get(s, 0.0)
                  - DEPTH_COST * block.depth)
        elif block.hits > 0:
            k += SHARED_BONUS
        return k

    def on_idle(self, block, now):
        self.sess_idle[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def _c(self, block):
        return "m" if self.sess_n[block.session] >= 2 else (
            "s" if block.hits > 0 else "n")

    def _b(self, age):
        a = age / 1000
        return 0 if a < 10 else 1 if a < 30 else 2 if a < 60 else 3 if a < 120 \
            else 4 if a < 300 else 5

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.st["hit_" + self._c(block)][self._b(now - block.idle_since)] += 1
        self.idle.pop(block.id, None)

    def _lb(self, L):
        return 0 if L < 16 else 1 if L < 32 else 2 if L < 64 else 3 if L < 128 \
            else 4 if L < 256 else 5

    def on_evicted(self, block, now):
        if not block.is_output and self.sess_n[block.session] == 1:
            b = self._lb(self.t1len[block.session])
            self.st["n1ev_by_len"][b] += 1
            self.evh[block.hash] = (b, now, block.session)
        self.idle.pop(block.id, None)

    def stats(self):
        return {k: " ".join(str(round(x)) for x in v) for k, v in sorted(self.st.items())}

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims
