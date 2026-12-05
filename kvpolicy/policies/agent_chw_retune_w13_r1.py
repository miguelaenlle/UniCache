"""Eviction: generated-token blocks first (never reused), then prompt blocks by
idle time plus a bonus for blocks that have been reused (shared prefixes).
Admission: first come first served (the queue is rarely longer than a few)."""
import collections
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 30000.0  # credit per reuse of a block
HIT_CAP = 64
DEPTH_MS = 20.0        # deeper blocks go sooner: they are useless without their prefix
TURN_BONUS_MS = 0.0  # credit for blocks of a session seen in 2+ requests


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.n_out = 0
        self.n_hit_blocks = 0
        self.max_queue = 0
        self.qstats = collections.Counter()
        self.n_idle_max = 0
        self.gone = {}
        self.uses = {}  # prefix hash -> times computed or reused, across evictions
        self.sess_reqs = {}  # session -> request ids seen (capped at 3)

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        if block.is_output:
            key = -1e18 + now
            self.n_out += 1
        else:
            key = now + HIT_BONUS_MS * math.log2(min(self.uses.get(block.hash, 1), HIT_CAP)) - block.depth * DEPTH_MS
            if block.session is not None and len(self.sess_reqs.get(block.session, ())) > 1:
                key += TURN_BONUS_MS
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_cached(self, block, now):
        if not block.is_output:
            self.uses[block.hash] = self.uses.get(block.hash, 0) + 1
        g = self.gone.pop(block.hash, None)
        if g is not None:
            st = self.qstats
            st["re_same_sess" if g[0] == block.session else "re_other_sess"] += 1
            st["re_hits_%d" % min(g[1], 5)] += 1
            st["re_depth_%d" % min(g[2] // 64, 8)] += 1
            st["re_idle_s_%d" % min(int(g[3] / 5000), 8)] += 1
            st["re_gap_s_%d" % min(int((now - g[4]) / 5000), 8)] += 1
        if block.session is not None:
            r = self.sess_reqs.get(block.session)
            if r is None:
                self.sess_reqs[block.session] = {block.request}
            elif len(r) < 3:
                r.add(block.request)

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.uses[block.hash] = self.uses.get(block.hash, 0) + 1
        if block.hits == 1:
            self.n_hit_blocks += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.gone[block.hash] = (block.session, block.hits, block.depth, now - block.idle_since, now)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        if len(idle) > self.n_idle_max:
            self.n_idle_max = len(idle)
        self.qstats["evict_calls"] += 1
        self.qstats["idle_sum"] += len(idle)
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) > self.max_queue:
            self.max_queue = len(waiting)
        st = self.qstats
        st["calls"] += 1
        st["run_%d" % (running // 8)] += 1
        for w in waiting:
            if w.preempted:
                st["preempted_seen"] += 1
            if w.computed_tokens:
                st["computed_seen"] += 1
            if now - w.first_seen > 500:
                st["wait_gt_500"] += 1
        if len(waiting) < 2:
            return [0] if waiting else []
        return sorted(range(len(waiting)),
                      key=lambda i: (not waiting[i].preempted,
                                     waiting[i].prompt_tokens - waiting[i].computed_tokens))

    def stats(self):
        return {"output_idle": self.n_out, "reused_blocks": self.n_hit_blocks,
                "max_queue": self.max_queue, "q": dict(self.qstats),
                "idle_at_evict_max": self.n_idle_max}
