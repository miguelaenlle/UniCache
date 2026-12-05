"""Blockwise LRU that evicts known-dead blocks first and shifts the rest.

Evicted first, oldest first ("dead"):
  - generated-token blocks (never reused);
  - the last prompt block of a request when it turns idle: the next turn
    almost always departs from the previous prompt within its final block;
  - once a session's next prompt departs from its previous one at depth d,
    the previous prompt's idle blocks at depth >= d.
Everything else is ranked once when it turns idle, smallest key evicted first:
  key = idle time - gap_w * the session's typical idle-to-next-turn gap,
  minus a huge penalty for unreused blocks of sessions seen for one turn only
  (two thirds of sessions never come back).
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base


def _b(x):
    for e in (8, 16, 32, 64, 128, 192, 256, 320, 384, 512, 768, 1024):
        if x < e:
            return "<%d" % e
    return ">=1024"


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.turn1_penalty = params.get("turn1_penalty", 1e9)
        self.gap_w = params.get("gap_w", 0.5)
        self.gap0 = params.get("gap0", 20000.0)  # prior turn gap, ms
        self.alpha = params.get("alpha", 0.3)
        self.tail_dead = params.get("tail_dead", True)
        self.purge = params.get("purge", True)
        self.dead = {}       # idle blocks to evict first, oldest first
        self.heap = []
        self.idle = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.turns = Counter()
        self.gap = {}        # session -> EMA of idle-to-next-turn gap, ms
        self.last_idle = {}  # session -> last time one of its blocks turned idle
        self.cur = {}        # session -> [request, {depth: block id}, max prompt depth]
        self.c = Counter()
        self.reset_pen = params.get("reset_pen", 20000.0)  # ms at certain reset
        self.head = params.get("head", 8)  # blocks a reset keeps (system prompt)
        self.resets = Counter()   # session -> follow-ups that restarted from the head
        self.follows = Counter()  # session -> follow-ups
        self.n_reset = 0
        self.n_follow = 0

    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        cur = self.cur.get(s)
        if cur is None or cur[0] != block.request:
            # first block this request computes: everything above it was a hit
            self.turns[s] += 1
            li = self.last_idle.get(s)
            if li is not None:
                g = now - li
                old = self.gap.get(s)
                self.gap[s] = g if old is None else old + self.alpha * (g - old)
            if cur is not None:
                self.follows[s] += 1
                self.n_follow += 1
                if self.purge:
                    self._purge(cur[1], block)
            cur = self.cur[s] = [block.request, {}, -1]
        cur[1][block.depth] = block.id
        if block.depth > cur[2]:
            cur[2] = block.depth

    def _purge(self, prev, block):
        """The new prompt departs from the previous one at block.depth."""
        d0 = block.depth
        pid = prev.get(d0)
        if pid is None or pid == block.id:
            return  # nothing there, or a recompute of the same block
        if d0 < self.head and max(prev) - d0 >= 31:
            self.resets[block.session] += 1
            self.n_reset += 1
        idle, dead = self.idle, self.dead
        for d, bid in prev.items():
            if d >= d0 and bid in idle:
                del idle[bid]
                dead[bid] = None
                self.c["purged"] += 1

    def key(self, block, now):
        s = block.session
        if block.hits == 0 and (s is None or self.turns[s] <= 1):
            return now - self.turn1_penalty
        if s is None:
            return now
        k = now - self.gap_w * self.gap.get(s, self.gap0)
        if block.depth >= self.head:
            g = (self.n_reset + 1.0) / (self.n_follow + 5.0)
            p = (self.resets[s] + 2.0 * g) / (self.follows[s] + 2.0)
            k -= self.reset_pen * p
        return k

    def on_idle(self, block, now):
        s = block.session
        if s is not None:
            self.last_idle[s] = now
        if block.is_output:
            self.dead[block.id] = None
            return
        if self.tail_dead and s is not None:
            cur = self.cur.get(s)
            if cur is not None and cur[0] == block.request and block.depth == cur[2]:
                self.dead[block.id] = None
                self.c["tail"] += 1
                return
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.dead.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.dead.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.dead:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        multi = [s for s, f in self.follows.items() if f >= 5]
        rates = sorted(self.resets[s] / self.follows[s] for s in multi)
        q = [round(rates[int(x * (len(rates) - 1))], 3) for x in (0.1, 0.25, 0.5, 0.75, 0.9)] if rates else []
        return {"c": dict(self.c), "n_reset": self.n_reset, "n_follow": self.n_follow,
                "reset_rate_q": q}
