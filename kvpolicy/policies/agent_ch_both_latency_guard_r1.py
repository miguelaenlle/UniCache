"""Joint policy.

Eviction: generated-token blocks first, then blocks of short prompts (never
reused here), then unreused long-prompt blocks, then reused blocks in tiers by
hit count; oldest idle first within a tier (a request's tail before its head).

Admission: short prompts first, shortest first with aging; long prompts (which
also generate ~700 tokens) behind them in arrival order. Anything waiting over
AGE_MS goes ahead of fresh short prompts, oldest first."""
import heapq

from kvpolicy.api import Policy as Base

AGE_MS = 1e12  # short prompts waiting longer than this: admitted in arrival order first
RATE = 2.0  # tokens of priority gained per ms waited
LONG_TOKENS = 2048  # long prompts also generate long answers
SHORT_BLOCKS = 32  # prompts under 512 tokens: never reused in these traces
HIT_TIERS = 4  # blocks reused more often are evicted later


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.req_depth = {}  # request -> deepest prompt block seen
        self.evicted = [0] * (HIT_TIERS + 3)

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.depth >= self.req_depth.get(block.request, -1):
            self.req_depth[block.request] = block.depth

    def on_idle(self, block, now):
        self.seq += 1
        if block.is_output:
            tier = 0
        elif block.hits == 0:
            tier = 1 if self.req_depth.get(block.request, 0) < SHORT_BLOCKS else 2
        else:
            tier = 2 + min(block.hits, HIT_TIERS)
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (tier, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.depth == 0:  # the head goes last; the request's blocks were all ranked already
            self.req_depth.pop(block.request, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            tier, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.evicted[tier] += 1
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        def key(i):
            w = waiting[i]
            if w.preempted:
                return (0, w.first_seen)
            if w.prompt_tokens >= LONG_TOKENS:
                return (2, w.first_seen)
            age = now - w.first_seen
            if age > AGE_MS:
                return (0, w.first_seen)
            return (1, w.prompt_tokens - w.computed_tokens - RATE * age)
        return sorted(range(len(waiting)), key=key)

    def stats(self):
        return {"evicted_by_tier": self.evicted, "idle_now": len(self.idle)}
