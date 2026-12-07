"""Shortest prompt first with aging and a hard deadline; LRU eviction.

Queue: admit the request with the shortest prompt first. Waiting time lowers
the key (aging), and a request that has waited longer than DEADLINE goes ahead
of all others (oldest first), so the tail of time-to-first-token stays bounded.

Cache: idle blocks leave in least-recently-idle order (tail before head)."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_W = 0.002  # tokens of priority gained per ms of waiting
DEADLINE = 3.0e6  # ms waited after which a request goes ahead of all others (oldest first)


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
        keys = []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if age > DEADLINE:
                keys.append((-1e12 - age, i))
            else:
                keys.append((w.prompt_tokens - AGE_W * age, i))
        keys.sort()
        return [i for _, i in keys]
