"""Joint policy.

Eviction: tiers, then a key inside each tier.
  1  output blocks and never-hit blocks of short prompts (< SHORT blocks)   LRU
  3  other prompt blocks: recency plus BONUS idle events per past reuse
Admission: shortest prompt first, minus K tokens per ms waited.
"""
import heapq

from kvpolicy.api import Policy as Base

SHORT = 128  # blocks: prompts under 2k tokens
BONUS = 3000  # idle events of extra life per past reuse of a block
K = 4.0  # prompt tokens forgiven per ms waited (linear aging)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}      # id -> stamp of live heap entry
        self.seq = 0
        self.reqlen = {}    # request -> deepest cached block + 1

    # ---- cache ----
    def on_cached(self, block, now):
        r = block.request
        d = block.depth + 1
        if d > self.reqlen.get(r, 0):
            self.reqlen[r] = d

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output or (block.hits == 0 and self.reqlen.get(block.request, 0) < SHORT):
            tier, rank = 1, self.seq
        else:
            tier, rank = 3, self.seq + BONUS * block.hits
        heapq.heappush(self.heap, (tier, rank, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        def key(i):
            w = waiting[i]
            return (w.prompt_tokens - K * (now - w.first_seen), i)
        return sorted(range(len(waiting)), key=key)
