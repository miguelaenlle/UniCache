"""Joint policy: eviction ranks idle blocks by a key fixed when they turn idle
(output blocks first, then prompt blocks by recency boosted by reuse);
admission is first come first served."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.hit_bonus = params.get("hit_bonus", 20000.0)
        self.depth_cost = params.get("depth_cost", 20.0)
        self.hit_slope = params.get("hit_slope", 0.5)
        self.max_wait =params.get("max_wait", 1000.0)
        self.sess_cached = {}  # session -> deepest cached prompt block seen
        self.sess_bonus = params.get("sess_bonus", 0.0)
        self.sess_reqs = {}
        self.sess_last = {}
        self.n_out = 0
        self.n_idle = 0
        self.hits_by_depth = [0] * 8
        self.hitk = {}
        self.gaps = [0] * 25
        self.egaps = [0] * 25

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now - self.depth_cost * block.depth
        if block.hits:
            k += self.hit_bonus * (1.0 + self.hit_slope * min(block.hits - 1, 4))
        if self.sess_reqs.get(block.session, 0) >= 2:
            k += self.sess_bonus
        return k

    def on_cached(self, block, now):
        s = block.session
        if self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
        if not block.is_output and block.depth >= self.sess_cached.get(s, 0):
            self.sess_cached[s] = block.depth + 1

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.n_idle += 1
        if block.is_output:
            self.n_out += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.hits_by_depth[min(block.depth.bit_length(), 7)] += 1
        if was_idle:
            k = ("h0" if block.hits <= 1 else "h1+") + ("_s" if block.session is not None else "_n")
            self.hitk[k] = self.hitk.get(k, 0) + 1
            gap = now - block.idle_since
            self.gaps[min(int(gap).bit_length(), 24)] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            k = ("e0" if block.hits == 0 else "e1+") + ("_s" if block.session is not None else "_n")
            self.hitk[k] = self.hitk.get(k, 0) + 1
            self.egaps[min(int(now - block.idle_since).bit_length(), 24)] += 1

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
        """Requests waiting longer than max_wait go first, in arrival order;
        the rest by estimated uncached prompt tokens, fewest first."""
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs, sc, mw = self.block_size, self.sess_cached, self.max_wait

        def rank(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen >= mw:
                return (0, w.first_seen)
            return (1, w.prompt_tokens - bs * sc.get(w.session, 0))

        return sorted(range(len(waiting)), key=rank)

    def stats(self):
        return {"idle_events": self.n_idle, "output_idle": self.n_out,
                "hits_by_log2_depth": self.hits_by_depth, "k": self.hitk,
                "gap_log2ms": self.gaps, "evict_gap_log2ms": self.egaps}
