"""Joint policy.

Eviction, oldest idle first inside each tier:
  1. generated-token blocks (never reused in this workload)
  2. prompt blocks
Admission, arrival order inside each group:
  1. requests waiting longer than age_ms
  2. first turns (no earlier request of the session seen)
  3. follow-up turns
"""
from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}         # idle output blocks, insertion-ordered
        self.main = {}        # idle prompt blocks
        self.sess_first = {}  # session -> its first request seen in the cache
        self.age_ms = params.get("age_ms", 14000.0)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None:
            self.sess_first.setdefault(block.session, block.request)

    def on_idle(self, block, now):
        (self.out if block.is_output else self.main)[block.id] = None

    def _drop(self, bid):
        self.out.pop(bid, None)
        self.main.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims = []
        for tier in (self.out, self.main):
            for bid in tier:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        old, first, follow = [], [], []
        sess_first = self.sess_first
        for i, w in enumerate(waiting):
            if now - w.first_seen > self.age_ms:
                old.append(i)
            elif sess_first.get(w.session, w.request) != w.request:
                follow.append(i)
            else:
                first.append(i)
        return old + first + follow
