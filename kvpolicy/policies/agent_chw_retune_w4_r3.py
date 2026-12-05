"""Frequency-weighted LRU eviction (generated-token blocks first, shallow
blocks kept longer) with aged shortest-uncached-prompt-first admission."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0   # idle-time credit per log2(1 + hits)
DEPTH_MS = 10.0          # idle-time debit per block of depth
AGE_SCALE_MS = 4000.0    # a request's size counts half after waiting this long
AGE_LIMIT_MS = 6000.0    # waiting longer than this: served in arrival order
SESSION_CREDIT = 1.0     # share of a session's cached prompt blocks assumed reused


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.session_blocks = {}  # session -> prompt blocks of it in the cache

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.session_blocks[s] = self.session_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18
        else:
            key = (now + HIT_BONUS_MS * math.log2(1 + block.hits)
                   - DEPTH_MS * block.depth)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            left = self.session_blocks.get(s, 0) - 1
            if left > 0:
                self.session_blocks[s] = left
            else:
                self.session_blocks.pop(s, None)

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
        old, young = [], []
        sb, bs = self.session_blocks, self.block_size
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > AGE_LIMIT_MS:
                old.append(i)
            else:
                cached = SESSION_CREDIT * bs * sb.get(w.session, 0)
                work = max(w.prompt_tokens - w.computed_tokens - cached, bs)
                young.append((work / (1.0 + (now - w.first_seen) / AGE_SCALE_MS), i))
        young.sort()
        return old + [i for _, i in young]
