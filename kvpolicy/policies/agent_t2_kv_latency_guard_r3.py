"""Tiered LRU by expected reuse.

An idle block's priority is the time it turned idle plus a bonus (ms of extra
life), so stale blocks of valuable sessions still age out eventually:
  - output blocks: evicted first (never reused);
  - blocks of sessions with more than one request, or whose first prompt was
    short (short opening prompts usually start long sessions): BONUS_MULTI;
  - blocks already reused get more life per reuse (proven prefixes);
  - prefixes known to be shared across sessions (recomputed by a different
    session after an eviction): BONUS_SHARED;
  - everything else (long one-off prompts): no bonus.
"""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MULTI = 40000.0
BONUS_TURN = 0.0    # per request seen in the session, up to MAX_TURNS
MAX_TURNS = 10
BONUS_HIT = 30000.0   # per reuse, up to MAX_HITS
MAX_HITS = 4
BONUS_SHARED = 0.0
SHORT_DEPTH = 8         # blocks; first prompts shorter than this often return
W_MID = 0.6            # bonus share for first prompts of 8-15 blocks
MAX_TRACKED = 100000    # cap on remembered evicted / shared hashes


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.req_seen = set()
        self.sess_reqs = {}    # session -> number of requests seen
        self.first_depth = {}  # session -> deepest prompt block of request 1
        self.evicted = {}      # hash of evicted prompt block -> its session
        self.shared = set()    # hashes recomputed by another session
        self.n_shared_idle = 0

    def on_cached(self, block, now):
        r, s = block.request, block.session
        if r not in self.req_seen:
            self.req_seen.add(r)
            if s is not None:
                self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
        if s is not None and not block.is_output and self.sess_reqs.get(s) == 1:
            if block.depth > self.first_depth.get(s, -1):
                self.first_depth[s] = block.depth
        if self.evicted:
            es = self.evicted.pop(block.hash, s)
            if es != s and len(self.shared) < MAX_TRACKED:
                self.shared.add(block.hash)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + BONUS_HIT * min(block.hits, MAX_HITS)
        if block.hash in self.shared:
            self.n_shared_idle += 1
            k += BONUS_SHARED
        s = block.session
        c = self.sess_reqs.get(s, 0) if s is not None else 0
        if c > 1:
            return k + BONUS_MULTI + BONUS_TURN * min(c, MAX_TURNS)
        if c == 1:
            d = self.first_depth.get(s, 0)
            if d < SHORT_DEPTH:
                return k + BONUS_MULTI
            if d < 2 * SHORT_DEPTH:
                return k + BONUS_MULTI * W_MID
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            if len(self.evicted) >= MAX_TRACKED:
                self.evicted.clear()
            self.evicted[block.hash] = block.session

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        if len(heap) > 4 * self.capacity_blocks:
            self.heap = [e for e in heap if idle.get(e[2]) == e[3]]
            heapq.heapify(self.heap)
        return victims

    def stats(self):
        return {"shared_hashes": len(self.shared), "shared_idle": self.n_shared_idle}
