"""Joint policy: frequency-aware LRU eviction (output blocks first, reused
prefix blocks protected), and FCFS admission with a short-prompt preference
bounded by aging."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 35000.0
SESSION_BONUS_MS = 90000.0  # credit for blocks of sessions with >1 request   # idle-time credit per log2(1+hits)
DEPTH_MS = 20.0        # penalty per block depth (deeper = evicted sooner)
AGE_LIMIT_MS = 1500.0     # waiting longer than this goes strictly FCFS


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.n_hit_blocks = 0
        self.hit_depths = 0
        self.out_evicted = 0
        self.evicted_with_hits = 0
        self.sess_last_req = {}
        self.multi = set()

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_BONUS_MS * math.log2(1 + block.hits) - DEPTH_MS * block.depth
        if block.session in self.multi:
            k += SESSION_BONUS_MS
        return k

    def on_cached(self, block, now):
        sess = block.session
        if sess is not None:
            last = self.sess_last_req.get(sess)
            if last is not None and last != block.request:
                self.multi.add(sess)
            self.sess_last_req[sess] = block.request

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if block.hits == 1:
            self.n_hit_blocks += 1
            self.hit_depths += block.depth

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output:
            self.out_evicted += 1
        elif block.hits:
            self.evicted_with_hits += 1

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
        old = [i for i, w in enumerate(waiting) if w.preempted or now - w.first_seen > AGE_LIMIT_MS]
        oldset = set(old)
        rest = [i for i in range(len(waiting)) if i not in oldset]
        rest.sort(key=lambda i: waiting[i].prompt_tokens - waiting[i].computed_tokens)
        return old + rest

    def stats(self):
        return {
            "hit_blocks": self.n_hit_blocks,
            "mean_hit_depth": self.hit_depths / max(1, self.n_hit_blocks),
            "out_evicted": self.out_evicted,
            "evicted_with_hits": self.evicted_with_hits,
            "multi_sessions": len(self.multi),
        }
