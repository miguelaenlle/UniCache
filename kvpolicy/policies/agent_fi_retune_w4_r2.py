"""Output blocks evicted first, then LRU prompt blocks; admission shortest
estimated prefill first (prompt minus what the session likely has cached), with aging."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_TOK_PER_MS = 2.0  # each ms of waiting offsets this many prefill tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, oldest first
        self.idle = {}  # idle prompt blocks, oldest first
        self.sess = {}  # session -> cached prompt depth (blocks)

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            if block.depth + 1 > self.sess.get(block.session, 0):
                self.sess[block.session] = block.depth + 1

    def on_idle(self, block, now):
        (self.out if block.is_output else self.idle)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            d = self.sess.get(block.session)
            if d is not None and block.depth < d:
                if block.depth == 0:
                    del self.sess[block.session]
                else:
                    self.sess[block.session] = block.depth

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs, sess = self.block_size, self.sess

        def cost(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            c = w.prompt_tokens - w.computed_tokens
            if w.session is not None:
                c -= min(sess.get(w.session, 0) * bs, c)
            return c - (now - w.first_seen) * AGE_TOK_PER_MS

        return sorted(range(len(waiting)), key=cost)
