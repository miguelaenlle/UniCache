"""LRU biased toward evicting deep blocks, with a sweep of abandoned blocks.

Measured under LRU: evicted blocks deeper than 1024 (16k+ tokens) are
recomputed only ~50% of the time and after long lags (~30 s), against ~80%
within a few seconds for shallower blocks. The key is the time a block
turned idle minus GAMMA per block of depth; deeper blocks are always later in
a prefix, so this never evicts a head before its own tail.
Blocks idle longer than T_DEAD are almost never reused (~3k reuses against
~56k evictions past 15 s) and go before ranked blocks. Generated-token
blocks, and never-reused blocks of short prompts (under 512 tokens, 0% hit
ratio in the traces), go first.
"""
import heapq

from kvpolicy.api import Policy as Base

GAMMA = 8.0       # ms of idle time charged per block of depth
T_DEAD = 15000.0  # ms idle after which a block is presumed abandoned
SHORT = 32        # prompts with fewer blocks than this are not kept


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}     # id -> stamp of the live heap entry
        self.lru = {}      # id -> time it turned idle, oldest first
        self.req_len = {}  # request -> deepest prompt block it computed
        self.seq = 0
        self.dead = 0
        self.short = 0

    def on_cached(self, block, now):
        if not block.is_output:
            r = block.request
            if block.depth > self.req_len.get(r, -1):
                self.req_len[r] = block.depth

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = -1e18
        elif block.hits == 0 and self.req_len.get(block.request, SHORT) < SHORT - 1:
            k = -1e17
            self.short += 1
        else:
            k = now - GAMMA * block.depth
            self.lru[block.id] = now
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.lru.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.lru.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle, lru = [], self.heap, self.idle, self.lru
        while heap and heap[0][0] < -1e16 and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        while lru and len(victims) < n:
            bid = next(iter(lru))
            if now - lru[bid] <= T_DEAD:
                break
            del lru[bid]
            del idle[bid]
            victims.append(bid)
            self.dead += 1
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                lru.pop(bid, None)
                victims.append(bid)
        return victims

    def stats(self):
        return {"dead": self.dead, "short": self.short}
