"""Joint policy: output-first, frequency-aware LRU eviction; shortest-work-first
admission (work = prompt tokens not expected in cache) with aging so the tail
does not starve."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0   # each reuse buys a block this much extra idle life
HIT_CAP = 4
DEPTH_MS = 0.0         # deeper blocks (prompt tails) go first
AGE_MS = 15000.0         # waiting this long puts a request ahead of all fresh ones
TOK_MS = 0.5           # ms of waiting worth one unit of cost
MISS_W = 10              # an uncached token costs about 10x a cached one


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.resident = {}  # session -> resident prompt blocks it computed
        self.n_hits = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.resident[s] = self.resident.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18 + now
        else:
            key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP) - DEPTH_MS * block.depth
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hits += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.resident.get(s, 0) - 1
            if c > 0:
                self.resident[s] = c
            else:
                self.resident.pop(s, None)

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
        if len(waiting) < 2:
            return list(range(len(waiting)))
        keys = []
        bs = self.block_size
        resident = self.resident
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if w.preempted or waited >= AGE_MS:
                keys.append((0, w.first_seen, i))
            else:
                cached = resident.get(w.session, 0) * bs if w.session is not None else 0
                miss = max(w.prompt_tokens - max(w.computed_tokens, cached), 0)
                cost = miss * MISS_W + w.prompt_tokens
                keys.append((1, cost * TOK_MS - waited, i))
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        return {"hits": self.n_hits, "sessions_resident": len(self.resident)}
