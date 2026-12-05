"""Joint policy: output blocks evicted first, then least recently used prompt blocks;
waiting requests ordered by estimated uncached prompt work, with aging."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 500.0  # each AGE_MS of waiting counts as this many tokens of work saved
AGE_TOKENS = 2000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks, never reused
        self.idle = {}      # insertion-ordered: oldest idle first
        self.sess_depth = {}  # session -> deepest cached prompt block + 1
        self.reordered = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            d = block.depth + 1
            if d > self.sess_depth.get(block.session, 0):
                self.sess_depth[block.session] = d

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            d = self.sess_depth.get(block.session, 0)
            if block.depth < d:
                self.sess_depth[block.session] = block.depth

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs = self.block_size
        sd = self.sess_depth
        keys = []
        for i, w in enumerate(waiting):
            cached = sd.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - min(cached, w.prompt_tokens), 0)
            age = now - w.first_seen
            keys.append((not w.preempted, work - age / AGE_MS * AGE_TOKENS, i))
        keys.sort()
        out = [k[2] for k in keys]
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"reordered": self.reordered, "sessions": len(self.sess_depth)}
