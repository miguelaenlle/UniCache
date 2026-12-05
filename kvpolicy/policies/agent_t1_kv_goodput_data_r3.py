"""Session-aware LRU.

Output blocks go first (never reused). Prompt blocks are ranked by the time
they turned idle plus a bonus proportional to how likely their session is to
send another request: a session that has sent only one request comes back a
third of the time, one that has sent two or more ~90%+ of the time (from
sweep/profile.json). Keys are fixed when a block turns idle, so each call is
a heap pop.
"""
import heapq
import random

from kvpolicy.api import Policy as Base

# P(session sends another request | it has sent k), from sweep/profile.json
P_NEXT = {1: 0.331, 2: 0.897, 3: 0.93, 4: 0.922, 5: 0.922, 6: 0.954,
          7: 0.963, 8: 0.977, 9: 0.996}


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp of live heap entry
        self.seq = 0
        self.sess_reqs = {}     # session -> number of distinct requests seen
        self.sess_last = {}     # session -> last request id seen
        self.bonus = params.get("bonus", 600.0)
        self.stable_w = params.get("stable_w", 0.0)
        self.sess_rank = {}
        self.rng = random.Random(12345)   # seconds
        self.sess_end = {}      # session -> last time one of its blocks idled (s)
        self.sess_gap = {}      # session -> EMA of idle-to-next-request gap (s)
        self.alpha = params.get("alpha", 0.1)
        self.gap_w = params.get("gap_w", 0.3)
        self.shared_hits = params.get("shared_hits", 10 ** 9)
        self.dead = []          # (deadline, seq, id, stamp) for multi-request sessions
        self.dead_min = params.get("dead_min", 1e9)
        self.dead_slack = params.get("dead_slack", 5.0)
        self.n_dead = 0
        self.size_w = params.get("size_w", 0.0)
        self.sess_size = {}     # session -> deepest prompt block cached
        self.gap_cap = params.get("gap_cap", 300.0)
        self.n_out = 0
        self.n_prompt = 0

    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output and block.depth > self.sess_size.get(s, 0):
            self.sess_size[s] = block.depth
        if s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
            end = self.sess_end.get(s)
            if end is not None:
                g = max(0.0, now / 1000.0 - end)
                old = self.sess_gap.get(s)
                self.sess_gap[s] = g if old is None else old + self.alpha * (g - old)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        s = block.session
        k = self.sess_reqs.get(s, 1) if s is not None else 1
        if k == 1 and block.hits >= self.shared_hits:
            k = 2  # reused while its session had one request: a shared prefix
        key = now / 1000.0 + self.bonus * P_NEXT.get(k, 1.0)
        g = self.sess_gap.get(s)
        if g is not None:
            key -= self.gap_w * min(g, self.gap_cap)
        key -= self.size_w * self.sess_size.get(s, 0)
        if s is not None and k >= 2:
            r = self.sess_rank.get(s)
            if r is None:
                r = self.sess_rank[s] = self.rng.random()
            key += self.stable_w * r
        return key

    def on_idle(self, block, now):
        if block.is_output:
            self.n_out += 1
        else:
            self.n_prompt += 1
            if block.session is not None:
                self.sess_end[block.session] = now / 1000.0
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))
        s = block.session
        if not block.is_output and s is not None and self.sess_reqs.get(s, 1) >= 2:
            g = self.sess_gap.get(s, self.dead_min)
            dl = now / 1000.0 + max(self.dead_min, self.dead_slack * g)
            heapq.heappush(self.dead, (dl, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle, dead = [], self.heap, self.idle, self.dead
        t = now / 1000.0
        # sessions silent far beyond their usual gap: probably finished
        while dead and len(victims) < n and dead[0][0] <= t:
            _, _, bid, stamp = heapq.heappop(dead)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.n_dead += 1
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"idle_out": self.n_out, "idle_prompt": self.n_prompt,
                "sessions": len(self.sess_reqs), "evicted_dead": self.n_dead}
