"""Starting policy: least recently used eviction, first come first served admission
(vLLM's own behaviour). One object decides both."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # insertion-ordered: oldest idle first

    # ---- cache ----
    def on_idle(self, block, now):
        self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        return list(islice(self.idle, n))

    # ---- queue ----
    def order(self, waiting, running, now):
        """`waiting`: list of kvpolicy.sched_api.Waiting in queue order. Return positions in the
        order to admit; leave a position out to hold that request back for this pass."""
        return list(range(len(waiting)))
