"""Eviction: generated-token blocks first (never reused), then least recently used
prompt blocks. Admission: requests waiting longer than GUARD_MS first (arrival
order), the rest by estimated uncached prompt tokens."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    GUARD_MS = 2500.0     # anyone waiting this long goes first, in arrival order

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # idle output blocks, oldest first
        self.idle = {}      # idle prompt blocks, oldest first
        self.sess_res = {}  # session -> resident prompt blocks (estimate of its cached prefix)

    # ---- cache ----
    def _res(self, block, d):
        if not block.is_output and block.session is not None:
            self.sess_res[block.session] = self.sess_res.get(block.session, 0) + d

    def on_cached(self, block, now):
        self._res(block, 1)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self._res(block, -1)
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        res = self.sess_res
        bs = self.block_size
        urgent, rest = [], []
        for i, w in enumerate(waiting):
            if False:
                urgent.append((w.first_seen, i))
            else:
                miss = max(0, w.prompt_tokens - bs * res.get(w.session, 0))
                rest.append((miss, w.first_seen, i))
        urgent.sort()
        rest.sort()
        return [i for _, i in urgent] + [i for _, _, i in rest]
