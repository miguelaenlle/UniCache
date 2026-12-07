"""Eviction: generated-token blocks and never-reused blocks that continue an
already cached prefix first, then never-reused blocks of prompts that started
from scratch (possible new shared prefixes), then reused prompt blocks;
least recently used within each.
Admission: shortest prompt first, with aging."""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 1.0  # queue aging: 1 s of waiting offsets 1000 prompt tokens

class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.start = {}  # request -> depth of its first computed block (= blocks it found cached)
        # diagnostics: idle turns and hits per tier
        self.n_idle = [0, 0, 0]
        self.n_hit = [0, 0, 0]

    # ---- cache ----
    def key(self, block, now):
        # tiers: generated or continuation, fresh prompt, reused prompt; LRU within
        if block.hits:
            return (2, now)
        if block.is_output or self.start.get(block.request, 0) > 0:
            return (0, now)
        return (1, now)

    def on_cached(self, block, now):
        if not block.is_output and block.request not in self.start:
            self.start[block.request] = block.depth

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        k = self.key(block, now)
        self.n_idle[k[0]] += 1
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if block.hits <= 1:
            self.n_hit[0 if block.is_output or self.start.get(block.request, 0) > 0 else 1] += 1
        else:
            self.n_hit[2] += 1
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
        if len(waiting) < 2:
            return list(range(len(waiting)))
        keys = [(not w.preempted, w.prompt_tokens - AGE_TOKENS_PER_MS * (now - w.first_seen))
                for w in waiting]
        return sorted(range(len(waiting)), key=lambda i: keys[i])

    def stats(self):
        return {"idle_by_tier": self.n_idle, "first_hits_by_tier": self.n_hit,
                "requests_with_prefix_hit": sum(1 for d in self.start.values() if d > 0),
                "requests": len(self.start)}
