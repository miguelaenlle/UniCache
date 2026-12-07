"""Joint policy: evict output blocks and never-hit prompt blocks of multi-request
sessions first, then other never-hit prompt blocks, then hit prompt blocks
(each tier oldest idle first); admission in arrival order."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        # tiers in eviction order; dicts keep idle order (oldest first)
        self.first = {}  # output blocks + never-hit blocks of multi-request sessions
        self.cold = {}   # other never-hit prompt blocks
        self.hot = {}    # prompt blocks hit at least once
        self.tiers = (self.first, self.cold, self.hot)
        self.sess_last = {}  # session -> last request seen computing a block
        self.sess_n = {}     # session -> distinct requests seen
        self.victims = [0, 0, 0]

    def on_cached(self, block, now):
        s = block.session
        if not block.is_output and s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_n[s] = self.sess_n.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output or (not block.hits and self.sess_n.get(block.session, 0) >= 2):
            self.first[block.id] = None
        elif block.hits:
            self.hot[block.id] = None
        else:
            self.cold[block.id] = None

    def _drop(self, block):
        for t in self.tiers:
            t.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)

    def select_victims(self, n, now):
        v = []
        for i, t in enumerate(self.tiers):
            if len(v) >= n:
                break
            k = len(v)
            v.extend(islice(t, n - k))
            self.victims[i] += len(v) - k
        return v

    def order(self, waiting, running, now):
        return list(range(len(waiting)))

    def stats(self):
        return {"victims_first_cold_hot": self.victims}
