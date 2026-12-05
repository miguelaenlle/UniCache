"""Deadline-aware admission with session-aware eviction.

Queue: a request that already waited past the 2 s first-token target is lost for
goodput, so requests that can still make it go first; among those, cheaper
prefills (prompt minus what the session still has cached) go first. Expired
requests run only with what is left over.

Cache: generated-token blocks are never reused, so they go first; then prompt
blocks least recently used."""
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

TTFT_MS = 1750.0
MS_PER_TOKEN = 0.3
AGE_W = 3.0
HOT_TIER = False
MODE = "sjf"
HOLD_LATE = True


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # output blocks, oldest idle first
        self.idle = {}       # prompt blocks never reused, oldest idle first
        self.hot = {}        # prompt blocks reused at least once
        self.sess_blocks = defaultdict(int)  # session -> resident prompt blocks
        self.n_late = 0
        self.n_orders = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        elif HOT_TIER and block.hits > 0:
            self.hot[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.hot.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.hot.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        v = list(islice(self.out_idle, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.hot, n - len(v)))
        return v

    # ---- queue ----
    def miss_tokens(self, w):
        cached = self.sess_blocks.get(w.session, 0) * self.block_size if w.session is not None else 0
        return max(w.prompt_tokens - cached, 0)

    def order(self, waiting, running, now):
        self.n_orders += 1
        pre, live, late = [], [], []
        for i, w in enumerate(waiting):
            if w.preempted:
                pre.append(i)
            elif now - w.first_seen + MS_PER_TOKEN * self.miss_tokens(w) < TTFT_MS:
                live.append(i)
            else:
                late.append(i)
        if MODE == "sjf":
            live.sort(key=lambda i: self.miss_tokens(waiting[i]) - AGE_W * (now - waiting[i].first_seen))
        self.n_late += len(late)
        if HOLD_LATE:
            return pre + live
        return pre + live + late

    def stats(self):
        return {"late_seen": self.n_late, "orders": self.n_orders,
                "sessions_cached": len(self.sess_blocks)}
