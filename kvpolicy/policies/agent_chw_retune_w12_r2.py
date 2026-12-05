"""Eviction: generated-token blocks first (never reused), then prompt blocks by
idle time plus a bonus for blocks that have been reused (shared prefixes).
Admission: first come first served, with short / likely-cached prompts allowed
to jump ahead while the head of the queue has not waited long."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 40000.0  # extra "recency" per reuse, capped
MULTI_BONUS_MS = 30000.0  # blocks of sessions already seen with 2+ turns
HIT_CAP = 3
AGE_LIMIT_MS = 300.0     # never jump a request that has waited this long


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = {}  # session -> cached prompt blocks
        self.sess_last = {}    # session -> last request seen computing blocks
        self.sess_turns = {}   # session -> requests seen computing blocks
        self.hash_hits = {}    # prefix hash -> reuses, kept across evictions
        self.n_hit = 0
        self.n_hit_out = 0
        self.hit_depth = [0] * 8

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1
            if self.sess_last.get(s) != block.request:
                self.sess_last[s] = block.request
                self.sess_turns[s] = self.sess_turns.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18 + now
        else:
            h = self.hash_hits.get(block.hash, 0)
            key = now + HIT_BONUS_MS * math.log2(1 + h)
            if block.session is not None and self.sess_turns.get(block.session, 0) >= 2:
                key += MULTI_BONUS_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.n_hit += 1
        hh = self.hash_hits
        hh[block.hash] = hh.get(block.hash, 0) + 1
        if len(hh) > 200000:
            self.hash_hits = {k: v >> 1 for k, v in hh.items() if v > 1}
        if block.is_output:
            self.n_hit_out += 1
        d = block.depth
        self.hit_depth[min(7, d.bit_length())] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if not block.is_output and s in self.sess_blocks:
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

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
        old = [i for i, w in enumerate(waiting)
               if w.preempted or now - w.first_seen >= AGE_LIMIT_MS]
        oldset = set(old)
        sb = self.sess_blocks
        bs = self.block_size

        def work(i):
            w = waiting[i]
            cached = min(sb.get(w.session, 0) * bs, w.prompt_tokens) if w.session is not None else 0
            return w.prompt_tokens - cached

        rest = sorted((i for i in range(len(waiting)) if i not in oldset), key=work)
        return old + rest

    def stats(self):
        return {"hits": self.n_hit, "hits_out": self.n_hit_out,
                "hit_depth_log2": self.hit_depth, "sessions_cached": len(self.sess_blocks)}
