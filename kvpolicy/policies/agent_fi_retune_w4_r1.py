"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by
a key fixed when they turn idle: idle time plus a bonus for blocks that were
reused before (shared prefixes such as system prompts come back across
sessions). Ties keep vLLM's tail-before-head order.
Admission: shortest estimated uncached prompt first. The uncached part is
estimated from how many prompt blocks of the request's session are cached.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # insertion-ordered idle output blocks
        self.heap = []
        self.idle = {}       # id -> stamp of live heap entry
        self.seq = 0
        self.bonus = params.get("bonus", 30000.0)  # ms per past reuse
        self.max_hits = params.get("max_hits", 3)
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.block_sess = {}

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1
            self.block_sess[block.id] = block.session

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        # shallow blocks are shared by more prompts: lose them last
        key = now + self.bonus / (1 + block.depth)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        s = self.block_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            if len(out) >= n:
                return out
            out.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks

        def cost(i):
            w = waiting[i]
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            return max(w.prompt_tokens - cached, 0)

        return sorted(range(len(waiting)), key=cost)
