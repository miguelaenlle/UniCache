"""Deadline-aware admission plus output-first LRU eviction.

Queue: a request that has already waited past the TTFT target (minus a
margin for its own prefill) cannot count toward goodput, so requests that can
still make it go first; late ones go after them, newest first.
Cache: LRU over idle blocks, but output blocks (never reused) go first."""
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

TTFT_MS = 2000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}      # prompt blocks, insertion-ordered: oldest idle first
        self.idle_out = {}  # output blocks
        self.slack = params.get("slack", 450.0)
        self.mode = params.get("mode", "edf")
        self.hold = params.get("hold", False)
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        (self.idle_out if block.is_output else self.idle)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        limit = TTFT_MS - self.slack
        live, late = [], []
        sb, bs = self.sess_blocks, self.block_size
        for i, w in enumerate(waiting):
            if now - w.first_seen < limit:
                cached = sb.get(w.session, 0) * bs if w.session is not None else 0
                live.append((max(w.prompt_tokens - cached, 0), i))
            else:
                late.append(i)
        if self.mode == "cost":
            live.sort()
        late.reverse()
        if self.hold and live:
            return [i for _, i in live]
        return [i for _, i in live] + late
