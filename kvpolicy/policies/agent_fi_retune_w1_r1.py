"""Joint policy: output-first then LRU eviction; admit cheapest-to-prefill first
(estimated uncached prompt tokens), with aging so nobody waits too long."""
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 1000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks: never reused, evict first
        self.idle = {}      # prompt blocks, insertion-ordered: oldest idle first
        self.sess_depth = defaultdict(int)  # session -> cached prompt blocks (approx)
        self.reordered = 0
        self.reorder = False

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            d = block.depth + 1
            if d > self.sess_depth[block.session]:
                self.sess_depth[block.session] = d

    def on_idle(self, block, now):
        (self.idle_out if block.is_output else self.idle)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        s = block.session
        if not block.is_output and s is not None and self.sess_depth.get(s, 0) > block.depth:
            self.sess_depth[s] = block.depth

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2 or not self.reorder:
            return list(range(len(waiting)))
        bs = self.block_size
        sd = self.sess_depth

        def key(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen > AGE_MS:
                return (0, w.first_seen, i)
            cached = sd.get(w.session, 0) * bs if w.session is not None else 0
            return (1, max(w.prompt_tokens - cached, 0), i)

        out = sorted(range(len(waiting)), key=key)
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"reordered": self.reordered, "sessions": len(self.sess_depth)}
