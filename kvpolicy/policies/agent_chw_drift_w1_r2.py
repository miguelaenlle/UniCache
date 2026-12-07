"""Three-tier LRU eviction (output, never-hit, hit); admission = preempted or overdue requests
first (oldest first), then the rest shortest prompt first."""
from itertools import islice

from kvpolicy.api import Policy as Base

DEADLINE = 240000.0  # ms: a request waiting longer than this goes first


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}     # idle generated-token blocks, oldest idle first
        self.idle = {}    # never-reused idle prompt blocks, oldest idle first
        self.reused = {}  # idle blocks that were hit at least once, oldest idle first

    # ---- cache ----
    # Evict generated-token blocks first (never reused), then never-reused prompt blocks;
    # blocks with hits (shared prefixes) go last.
    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        elif block.hits:
            self.reused[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.reused.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.reused.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.out, n))
        if len(victims) < n:
            victims += islice(self.idle, n - len(victims))
        if len(victims) < n:
            victims += islice(self.reused, n - len(victims))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        late, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > DEADLINE:
                late.append((w.first_seen, i))
            else:
                rest.append((w.prompt_tokens, i))
        late.sort()
        rest.sort()
        return [i for _, i in late] + [i for _, i in rest]
