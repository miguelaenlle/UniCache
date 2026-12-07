"""Joint policy: output-first LRU eviction; shortest-prompt-first admission
with an age guard (requests waiting longer than AGE_MS go first, oldest first)."""
from kvpolicy.api import Policy as Base

AGE_MS = 450_000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks: never reused, evict first
        self.idle = {}  # prompt blocks, insertion-ordered: oldest idle first

    # ---- cache ----
    def on_idle(self, block, now):
        (self.idle_out if block.is_output else self.idle)[block.id] = block

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        out = []
        for d in (self.idle_out, self.idle):
            for bid in d:
                if len(out) >= n:
                    return out
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        aged, rest = [], []
        for i, w in enumerate(waiting):
            (aged if now - w.first_seen > AGE_MS else rest).append(i)
        rest.sort(key=lambda i: waiting[i].prompt_tokens)
        return aged + rest
