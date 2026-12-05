"""Joint policy: cache-value eviction plus shortest-uncached-prompt-first admission
with aging, so long prompts cannot starve."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.age_tokens_per_ms = params.get("age", 0.5)
        self.busy = params.get("busy", 12)
        self.hold_ms = params.get("hold_ms", 10000.0)
        self.long_tokens = params.get("long_tokens", 2048)
        self.req_depth = {}  # request -> deepest prompt block it computed
        self.long_blocks = 2048 // block_size

    # ---- cache ----
    def key(self, block, now):
        # Output blocks are never reused; then blocks nobody has reused yet;
        # within a class, oldest first, deepest first.
        if block.is_output:
            return (0, 0, 0, 0, 0)
        # Only long prompts have ever been reused here; blocks of short
        # prompts go first.
        long = self.req_depth.get(block.request, 0) >= self.long_blocks
        return (1, long or block.hits > 0, block.hits > 0, now, -block.depth)

    def on_cached(self, block, now):
        if not block.is_output:
            d = self.req_depth
            if block.depth > d.get(block.request, -1):
                d[block.request] = block.depth

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.depth == 0:
            self.req_depth.pop(block.request, None)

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
        k = self.age_tokens_per_ms
        idx = range(len(waiting))
        if running >= self.busy:
            # Hold back fresh long prompts while the batch is busy: their
            # prefill slows every running request's next token.
            idx = [i for i in idx
                   if waiting[i].prompt_tokens - waiting[i].computed_tokens < self.long_tokens
                   or now - waiting[i].first_seen > self.hold_ms]
        return sorted(
            idx,
            key=lambda i: (not waiting[i].preempted,
                           waiting[i].prompt_tokens - waiting[i].computed_tokens
                           - k * (now - waiting[i].first_seen)),
        )
