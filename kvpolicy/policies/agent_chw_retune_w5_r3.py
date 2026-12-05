"""Joint policy: frequency- and session-boosted LRU eviction (generated-token
blocks first), first come first served admission with preempted requests first."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 4000.0     # each past reuse buys this much extra idle time
HIT_CAP = 20
RECOMPUTE_WEIGHT = 1       # a reuse that missed after eviction counts this much
SESSION_BONUS_MS = 60000.0  # blocks of sessions already seen with 2+ requests
AGE_TOKENS_PER_MS = 20.0  # waiting 1 ms is worth this many prompt tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_last_req = {}  # session -> last request seen computing blocks
        self.sess_reqs = {}      # session -> number of distinct requests seen
        self.n_multi = 0
        self.freq = {}  # prefix hash -> reuses (+ recomputes), survives eviction
        self.recomputed = 0

    # ---- cache ----
    def on_cached(self, block, now):
        h = block.hash
        if h in self.freq:  # recomputed after eviction: that was a demand too
            self.freq[h] += RECOMPUTE_WEIGHT
            self.recomputed += 1
        s = block.session
        if s is None:
            return
        if self.sess_last_req.get(s) != block.request:
            self.sess_last_req[s] = block.request
            c = self.sess_reqs.get(s, 0) + 1
            self.sess_reqs[s] = c
            if c == 2:
                self.n_multi += 1

    def on_idle(self, block, now):
        self.seq += 1
        if block.is_output:
            key = -1e18
        else:
            key = now + HIT_BONUS_MS * min(self.freq.get(block.hash, 0), HIT_CAP)
            if self.sess_reqs.get(block.session, 0) >= 2:
                key += SESSION_BONUS_MS
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.freq[block.hash] = self.freq.get(block.hash, 0) + 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.freq.setdefault(block.hash, 0)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def score(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            return (w.prompt_tokens - w.computed_tokens) - AGE_TOKENS_PER_MS * (now - w.first_seen)

        return sorted(range(len(waiting)), key=score)

    def stats(self):
        return {"sessions": len(self.sess_reqs), "multi_sessions": self.n_multi,
                "tracked_hashes": len(self.freq), "recomputed_blocks": self.recomputed}
