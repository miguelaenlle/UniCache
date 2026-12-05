"""Joint policy: hit-aware eviction (output blocks first, then prompt blocks
ranked by recency plus a bonus for reuse), and shortest-remaining-prefill-first
admission with aging so long prompts are not starved."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0# each past reuse buys this much extra stay (capped)
HIT_CAP = 64
CACHED_WEIGHT = 0.1      # cost of a cached prompt token relative to a miss
MS_PER_TOKEN = 20.0    # admission: prompt length converted to ms of waiting


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.n_hit_idle = 0
        self.n_out = 0
        self.sess_blocks = {}  # session -> cached prompt blocks
        self.hit_depth, self.hit_prior, self.hit_age = {}, {}, {}

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None and not block.is_output:
            self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18 + now
            self.n_out += 1
        else:
            key = now + HIT_BONUS_MS * math.log2(1 + min(block.hits, HIT_CAP))
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle:
            self.n_hit_idle += 1
            d = min(block.depth // 64, 8)
            self.hit_depth[d] = self.hit_depth.get(d, 0) + 1
            h = min(block.hits, 5)
            self.hit_prior[h] = self.hit_prior.get(h, 0) + 1
            a = min(int((now - block.idle_since) // 10000), 12)
            self.hit_age[a] = self.hit_age.get(a, 0) + 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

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
        sb, bs = self.sess_blocks, self.block_size

        def key(i):
            w = waiting[i]
            if w.preempted:
                return (0, w.first_seen)
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cached = min(cached, w.prompt_tokens)
            todo = w.prompt_tokens - cached + CACHED_WEIGHT * cached
            return (1, MS_PER_TOKEN * todo - (now - w.first_seen))
        return sorted(range(len(waiting)), key=key)

    def stats(self):
        return {"idle_hits": self.n_hit_idle, "output_idle": self.n_out,
                "sessions_cached": len(self.sess_blocks),
                "hit_depth64": self.hit_depth, "hit_prior_hits": self.hit_prior,
                "hit_age10s": self.hit_age}
