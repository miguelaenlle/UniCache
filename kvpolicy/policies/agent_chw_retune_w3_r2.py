"""Joint policy: eviction drops generated-token blocks first, then prompt
blocks never reused, then reused ones (LRU within each class); admission is
shortest-uncomputed-prompt first with aging, so long prompts are not starved."""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 2.0   # one second of waiting offsets 2,000 prompt tokens
LONG_TOKENS = 2048        # prompts this long are admitted one per pass
HIT_CAP = 4               # reused long-prompt blocks are kept longer the more hits they have
LONG_BLOCKS = 128         # a request with this many prompt blocks counts as long


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.n_hit_idle = 0
        self.n_idle = 0
        self.req_depth = {}  # request -> prompt blocks it computed (deepest + 1)
        self.out_depth = {}  # request -> deepest output block + 1

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output:
            d = self.req_depth.get(block.request, 0)
            if block.depth >= d:
                self.req_depth[block.request] = block.depth + 1
        else:
            d = self.out_depth.get(block.request, 0)
            if block.depth >= d:
                self.out_depth[block.request] = block.depth + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.n_idle += 1
        if block.hits:
            self.n_hit_idle += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            cls = 0
        elif self.req_depth.get(block.request, 0) < LONG_BLOCKS:
            cls = 3 if block.hits else 1
        else:
            cls = 4 if block.hits else 2
        heapq.heappush(self.heap, (cls, self.seq, block.id, block.stamp))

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
        def key(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            return (w.prompt_tokens - w.computed_tokens) - AGE_TOKENS_PER_MS * (now - w.first_seen)
        # At most one long prompt per pass: a second one sharing its prefix
        # then finds those blocks cached instead of recomputing them alongside.
        out, long_seen = [], False
        for i in sorted(range(len(waiting)), key=key):
            w = waiting[i]
            if w.prompt_tokens - w.computed_tokens >= LONG_TOKENS and not w.preempted:
                if long_seen:
                    continue
                long_seen = True
            out.append(i)
        return out

    def stats(self):
        buckets = {}
        for r, od in self.out_depth.items():
            p = self.req_depth.get(r, 0)
            b = 0 if p < 8 else 1 if p < 16 else 2 if p < 32 else 3 if p < 128 else 4
            e = buckets.setdefault(b, [0, 0, 0, 0])
            o = od - p
            e[0] += 1
            e[1] += o
            e[2] = max(e[2], o)
            e[3] += o * o
        return {"idle_events": self.n_idle, "idle_with_hits": self.n_hit_idle,
                "requests_with_output": len(self.out_depth), "requests": len(self.req_depth),
                "out_by_prompt_bucket": {str(b): [e[0], round(e[1] / e[0], 2), e[2],
                                                  round((e[3] / e[0] - (e[1] / e[0]) ** 2) ** 0.5, 2)]
                                         for b, e in sorted(buckets.items())}}
