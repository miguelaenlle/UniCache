"""Joint policy. Eviction order: generated-token blocks, then never-hit prompt
blocks of sessions that have sent only one request, then blocks of slow
sessions (mean gap between requests >= FAST_GAP), then the rest; least
recently used within each tier. Admission: first come first served."""
from itertools import islice

from kvpolicy.api import Policy as Base

FAST_GAP = 45000  # ms; plateau 30-60 s (3776-3791 ms), cliff below 30 s


class Policy(Base):
    MAX_RUNNING = 32

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest idle first
        self.idle_cold = {}  # idle never-hit prompt blocks of one-request sessions
        self.idle_slow = {}  # other idle prompt blocks of slow sessions
        self.idle = {}       # all other idle prompt blocks
        self.sess_last = {}  # session -> (latest request, time it first cached a block)
        self.sess_gap = {}   # session -> [sum of gaps, count]; absent = one request so far

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        last = self.sess_last.get(s)
        if last is None or last[0] != block.request:
            if last is not None:
                g = self.sess_gap.setdefault(s, [0.0, 0])
                g[0] += now - last[1]
                g[1] += 1
            self.sess_last[s] = (block.request, now)

    def on_idle(self, block, now):
        g = self.sess_gap.get(block.session)
        if block.is_output:
            self.idle_out[block.id] = now
        elif g is None and block.hits == 0:
            self.idle_cold[block.id] = now
        else:
            if g is not None and g[0] >= FAST_GAP * g[1]:
                self.idle_slow[block.id] = now
            else:
                self.idle[block.id] = now

    def _forget(self, block):
        self.idle_out.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_slow.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._forget(block)

    def on_evicted(self, block, now):
        self._forget(block)

    def select_victims(self, n, now):
        v = []
        for tier in (self.idle_out, self.idle_cold, self.idle_slow, self.idle):
            v.extend(islice(tier, n - len(v)))
            if len(v) >= n:
                break
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
