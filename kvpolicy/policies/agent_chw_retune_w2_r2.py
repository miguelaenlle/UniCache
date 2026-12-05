"""Joint policy: evict generated-token blocks first, then least recently used;
admit shortest prompts first (shortest job first)."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # output blocks: never reused, evicted first
        self.idle = {}      # prompt blocks, insertion-ordered: oldest idle first

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        if len(victims) < n:
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        # Shortest prompt first, but a request that has waited past the cap
        # goes ahead in arrival order so the tail stays bounded.
        cutoff = now - self.WAIT_CAP_MS

        def key(i):
            w = waiting[i]
            if w.preempted or w.first_seen <= cutoff:
                return (0, w.first_seen)
            return (1, w.prompt_tokens)
        return sorted(range(len(waiting)), key=key)

    WAIT_CAP_MS = 1200000.0
