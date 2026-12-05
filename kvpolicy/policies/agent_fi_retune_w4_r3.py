"""Output blocks first, then least recently used eviction; admission favours
requests with little prompt left to compute, with aging so none starve."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks: never reused
        self.idle = {}  # prompt blocks, insertion-ordered: oldest idle first
        self.sess_blocks = {}  # session -> cached prompt depth (rough)

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = self.sess_blocks
            if s.get(block.session, 0) < block.depth + 1:
                s[block.session] = block.depth + 1

    def on_idle(self, block, now):
        (self.idle_out if block.is_output else self.idle)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = self.sess_blocks
            if s.get(block.session, 0) > block.depth:
                s[block.session] = block.depth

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
        sb = self.sess_blocks

        def cost(i):
            w = waiting[i]
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            todo = max(w.prompt_tokens - cached, 0)
            return todo - 8.0 * (now - w.first_seen)

        return sorted(range(len(waiting)), key=cost)
