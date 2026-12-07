"""Frequency-aged LRU.

Generated-token blocks and never-hit blocks of short requests go first, oldest
idle first. Every other idle block is ranked by when it turned idle plus a
credit per past reuse, so frequently shared prefixes stay longer but still age
out. Within a request, blocks turn idle tail first and deeper blocks never have
more hits than shallower ones, so tails go before heads.
"""
import heapq

from kvpolicy.api import Policy as Base

SHORT_BLOCKS = 256  # prompts under 4k tokens are almost never shared here
HIT_CREDIT_MS = 30000.0  # how much longer one past reuse keeps a block
HIT_CAP = 8  # reuses beyond this earn no more credit


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.junk = {}  # id -> None, oldest idle first: evicted before anything else
        self.heap = []
        self.live = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.req_len = {}  # request -> deepest prompt block seen

    def on_cached(self, block, now):
        if not block.is_output:
            r = block.request
            if block.depth >= self.req_len.get(r, -1):
                self.req_len[r] = block.depth
            if len(self.req_len) > 200000:
                for r in list(self.req_len)[:100000]:
                    del self.req_len[r]

    def credit(self, block):
        return HIT_CREDIT_MS * min(block.hits, HIT_CAP)

    def on_idle(self, block, now):
        if block.is_output or (
            not block.hits and self.req_len.get(block.request, 0) < SHORT_BLOCKS
        ):
            self.junk[block.id] = None
            return
        self.seq += 1
        self.live[block.id] = block.stamp
        key = now + self.credit(block)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.junk.pop(block.id, None)
        self.live.pop(block.id, None)

    def on_evicted(self, block, now):
        self.junk.pop(block.id, None)
        self.live.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.junk:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, live = self.heap, self.live
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                victims.append(bid)
        return victims
