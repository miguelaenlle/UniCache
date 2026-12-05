"""Joint policy.

Eviction: generated-token blocks first (never reused), then least recently used
prompt blocks.

Admission: requests that can still meet the TTFT target go first; the prompt
tokens admitted per pass (minus the part estimated to be cached for the
session) are capped so that running requests keep a short time between tokens.
"""
from itertools import islice

from kvpolicy.api import Policy as Base

TTFT_MS = 1500.0
MAX_RUNNING = 16
PREFILL_CAP = 10 ** 9


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}  # idle generated-token blocks, oldest first
        self.idle = {}      # idle prompt blocks, oldest first
        self.depths = {}    # session -> {depth: count of cached prompt blocks}
        self.where = {}     # block id -> (session, depth)
        self.n_orders = 0
        self.n_late = 0
        self.dropped = set()
        self.n_cached = 0
        self.held_hist = {}

    # ---- cache ----
    def on_cached(self, block, now):
        self.n_cached += 1
        if block.is_output or block.session is None:
            return
        d = self.depths.get(block.session)
        if d is None:
            d = self.depths[block.session] = {}
        d[block.depth] = d.get(block.depth, 0) + 1
        self.where[block.id] = (block.session, block.depth)

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.n_cached -= 1
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        w = self.where.pop(block.id, None)
        if w is not None:
            d = self.depths[w[0]]
            c = d[w[1]] - 1
            if c:
                d[w[1]] = c
            else:
                del d[w[1]]
                if not d:
                    del self.depths[w[0]]

    def select_victims(self, n, now):
        v = list(islice(self.out_idle, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    def cached_tokens(self, w):
        d = self.depths.get(w.session)
        if not d:
            return 0
        limit = w.prompt_tokens // self.block_size
        k = 0
        while k < limit and k in d:
            k += 1
        return k * self.block_size

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_orders += 1
        room = MAX_RUNNING - running
        if room <= 0:
            return []
        fresh, late = [], []
        for i, w in enumerate(waiting):
            if now - w.first_seen > TTFT_MS:
                late.append(i)
                self.dropped.add(w.request)
            else:
                fresh.append(i)
        self.n_late += len(late)
        held = self.n_cached - len(self.idle) - len(self.out_idle)
        b = held * 10 // self.capacity_blocks
        self.held_hist[b] = self.held_hist.get(b, 0) + 1
        out, budget = [], PREFILL_CAP
        for i in reversed(fresh):
            if len(out) >= room:
                break
            w = waiting[i]
            cost = w.prompt_tokens - w.computed_tokens - self.cached_tokens(w)
            if out and cost > budget:
                break
            budget -= cost
            out.append(i)
        return out

    def stats(self):
        return {"orders": self.n_orders, "late_seen": self.n_late,
                "dropped": len(self.dropped),
                "held_tenths": sorted(self.held_hist.items()),
                "sessions_cached": len(self.depths)}
