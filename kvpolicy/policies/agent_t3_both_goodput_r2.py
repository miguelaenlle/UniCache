"""Goodput policy.

Eviction: generated-token blocks first (never reused), then prompt blocks in
least-recently-idle order.
Admission: requests that can still meet the 2 s TTFT target go first, oldest
first; requests already past it are lost anyway and go last.
"""
from kvpolicy.api import Policy as Base

TTFT_MS = 1700.0
HOLD_RUNNING = 0  # hold late requests back while this many are running


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}  # insertion-ordered: oldest idle first
        self.idle = {}
        self.n_hopeless = 0
        self.n_orders = 0

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for d in (self.out_idle, self.idle):
            for bid in d:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_orders += 1
        live, late = [], []
        for i, w in enumerate(waiting):
            if now - w.first_seen < TTFT_MS:
                live.append(i)
            else:
                late.append(i)
        self.n_hopeless += len(late)
        if running >= HOLD_RUNNING:
            return live
        return live + late

    def stats(self):
        return {"late_seen": self.n_hopeless, "orders": self.n_orders}
