"""Joint policy: frequency-aware eviction plus shortest-prompt-first admission
with aging (so long prompts are never starved past the tail limit)."""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.1   # each ms of waiting is worth this many prompt tokens
SHORT_BLOCKS = 32         # prompts under 512 tokens: evict their blocks first
MAX_WAIT_MS = 3800.0   # past this, a request goes to the front regardless


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.n_order = 0
        self.req_depth = {}  # request -> deepest prompt block cached
        self.n_reordered = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output:
            d = self.req_depth.get(block.request, -1)
            if block.depth > d:
                self.req_depth[block.request] = block.depth

    def key(self, block, now):
        if block.is_output:
            return (0, 0, now)
        if not block.hits and self.req_depth.get(block.request, 0) < SHORT_BLOCKS:
            return (0, 1, now)  # short prompts are never reused here
        # reused blocks are shared prefixes: keep them; shallower blocks are
        # needed by more prompts, so evict deeper ones first among equals
        return (1, min(block.hits, 3), -block.depth if block.hits else now)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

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
        self.n_order += 1
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def prio(i):
            w = waiting[i]
            waited = now - w.first_seen
            if w.preempted or waited >= MAX_WAIT_MS:
                return (0, -waited)
            return (1, (w.prompt_tokens - w.computed_tokens) - AGE_TOKENS_PER_MS * waited)

        return sorted(range(len(waiting)), key=prio)

    def stats(self):
        return {"order_calls": self.n_order}
