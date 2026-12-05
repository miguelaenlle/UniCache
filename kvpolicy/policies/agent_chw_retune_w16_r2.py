"""Frequency-aware LRU eviction with output blocks first; FCFS admission.

A prompt block's eviction key is the time it turned idle plus a bonus that
grows with how often it has been reused (shared prefixes stay), minus a small
penalty for depth (a prompt's tail goes before its head)."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 240000.0  # per log2(1 + hits)
DEPTH_MS = 5.0
MULTI_MS = 60000.0       # bonus for a session that has sent more than one request          # per block of depth
AGE_MS = 1500.0          # waiting longer than this: served in arrival order


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.n_hits = 0
        self.n_cached = 0
        self.n_out = 0
        self.hit_hist = [0] * 6
        self.session_blocks = defaultdict(int)  # session -> its prompt blocks in cache
        self.session_req = {}  # session -> first request seen caching blocks
        self.multi = set()     # sessions that have sent more than one request

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        h = block.hits
        b = math.log2(1 + h)
        m = MULTI_MS if block.session in self.multi else 0.0
        return now + HIT_BONUS_MS * b + m - DEPTH_MS * block.depth

    def on_cached(self, block, now):
        self.n_cached += 1
        if block.is_output:
            self.n_out += 1
        elif block.session is not None:
            s = block.session
            self.session_blocks[s] += 1
            last = self.session_req.get(s)
            if last is None:
                self.session_req[s] = block.request
            elif last != block.request:
                self.multi.add(s)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hits += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        h = block.hits
        self.hit_hist[min(h, 5)] += 1
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.session_blocks[s] - 1
            if c > 0:
                self.session_blocks[s] = c
            else:
                del self.session_blocks[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        if len(self.heap) > 4 * len(idle) + 10000:
            self.heap = [e for e in heap if idle.get(e[2]) == e[3]]
            heapq.heapify(self.heap)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        """Fewest uncomputed prompt tokens first (a session with prompt blocks
        in the cache counts those as computed); anything waiting longer than
        AGE_MS goes first, in arrival order."""
        if len(waiting) < 2:
            return list(range(len(waiting)))
        sb = self.session_blocks
        bs = self.block_size

        def k(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen > AGE_MS:
                return (0, i)
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            return (1, max(0, w.prompt_tokens - cached))
        return sorted(range(len(waiting)), key=k)

    def stats(self):
        return {"hits": self.n_hits, "cached": self.n_cached, "out": self.n_out,
                "evicted_by_hits": self.hit_hist}
