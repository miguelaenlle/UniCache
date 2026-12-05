"""Eviction: generated-token blocks first (never reused), then prompt blocks by
recency plus a bonus for how often that prefix has been reused (remembered
across evictions by prefix hash) and a small penalty for depth (tails are
shared less than heads).
Admission: first come first served (the queue is almost always short)."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0  # per doubling of past reuses
DEPTH_MS = 5.0
MULTI_BONUS_MS = 30000.0
AGE_MS = 1000.0        # per block of depth
MAX_HASHES = 200000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.uses = {}  # prefix hash -> times reused (survives eviction)
        self.sess_reqs = {}  # session -> up to 2 request ids seen
        self.ev_at = {}
        self.ev_sess = {}
        self.m = {"idle_hit_age": [0] * 4, "hit_depth": [0] * 8, "hit_out": 0, "hit_prompt": 0,
                  "recompute_age": [0] * 4, "recompute_same_sess": 0, "recompute_other_sess": 0}
        self.out_evicted = 0
        self.prompt_evicted = 0
        self.hit_evicted = 0

    # ---- cache ----
    def on_cached(self, block, now):
        reqs = self.sess_reqs.get(block.session)
        if reqs is None:
            if len(self.sess_reqs) > MAX_HASHES:
                self.sess_reqs.clear()
            reqs = self.sess_reqs[block.session] = set()
        if len(reqs) < 2:
            reqs.add(block.request)
        if not block.is_output and block.hash in self.uses:
            self.uses[block.hash] += 1  # recomputed after eviction: it was wanted
        t = self.ev_at.pop(block.hash, None)
        if t is not None:
            d = now - t
            b = 0 if d < 1000 else 1 if d < 10000 else 2 if d < 60000 else 3
            self.m["recompute_age"][b] += 1
            self.m["recompute_same_sess" if self.ev_sess.get(block.hash) == block.session else "recompute_other_sess"] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18 + now
        else:
            u = self.uses.get(block.hash, 0)
            key = now + HIT_BONUS_MS * math.log2(1 + u) - DEPTH_MS * block.depth
            if len(self.sess_reqs.get(block.session, ())) >= 2:
                key += MULTI_BONUS_MS  # a multi-turn session will likely come back
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        m = self.m
        if was_idle and block.idle_since is not None:
            d = now - block.idle_since
            b = 0 if d < 1000 else 1 if d < 10000 else 2 if d < 60000 else 3
            m["idle_hit_age"][b] += 1
        m["hit_depth"][min(block.depth // 64, 7)] += 1
        m["hit_out" if block.is_output else "hit_prompt"] += 1
        if not block.is_output:
            uses = self.uses
            uses[block.hash] = uses.get(block.hash, 0) + 1
            if len(uses) > MAX_HASHES:
                uses.clear()

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.ev_at[block.hash] = now
            self.ev_sess[block.hash] = block.session
        if block.is_output:
            self.out_evicted += 1
        else:
            self.prompt_evicted += 1
            if block.hits:
                self.hit_evicted += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        # Preempted or long-waiting requests first (protects the tail), then the
        # least prompt left to compute.
        def key(i):
            w = waiting[i]
            urgent = w.preempted or now - w.first_seen > AGE_MS
            return (0 if urgent else 1, w.prompt_tokens - w.computed_tokens, i)
        return sorted(range(len(waiting)), key=key)

    def stats(self):
        return {"out_evicted": self.out_evicted, "prompt_evicted": self.prompt_evicted,
                "hit_evicted": self.hit_evicted, "hashes": len(self.uses), **self.m}
