"""Joint policy: frequency/depth-aware eviction, shortest-estimated-work-first
admission with aging so no request waits much longer than under FCFS."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0   # an idle block that was reused before survives this much longer
DEPTH_MS = 0.0          # per-block-depth penalty: deeper blocks go first
AGE_TOKENS_PER_MS = 1.0  # aging: each ms waited counts as this many tokens of less work


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> resident prompt blocks
        self.blk_sess = {}
        self.n_hit_idle = 0
        self.n_out = 0
        self.max_wait = 0.0
        self.waiting_sessions = set()
        self.n_protect_fail = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.n_out += 1
        elif block.session is not None:
            self.sess_blocks[block.session] += 1
            self.blk_sess[block.id] = block.session

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18
        else:
            key = now + (HIT_BONUS_MS if block.hits else 0.0) - DEPTH_MS * block.depth
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.n_hit_idle += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.blk_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, bsess = self.waiting_sessions, self.blk_sess
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) == e[3]:
                if protect and bsess.get(bid) in protect:
                    deferred.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        if len(victims) < n:  # not enough: fall back to the protected blocks
            k = n - len(victims)
            deferred.sort()
            for e in deferred[:k]:
                del idle[e[2]]
                victims.append(e[2])
            deferred = deferred[k:]
            self.n_protect_fail += 1
        for e in deferred:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        keys = []
        for i, w in enumerate(waiting):
            wait = now - w.first_seen
            if wait > self.max_wait:
                self.max_wait = wait
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0)
            keys.append((work - AGE_TOKENS_PER_MS * wait, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"hit_idle": self.n_hit_idle, "out_blocks": self.n_out,
                "sessions_resident": len(self.sess_blocks), "max_wait": self.max_wait,
                "protect_fail": self.n_protect_fail}
