"""Eviction: generated-token blocks first (never reused), then least recently
used prompt blocks.
Admission: requests that have waited longer than AGE_MS first, oldest first;
the rest by estimated uncached prompt tokens, smallest first. The cached part
is estimated from the prompt blocks the request's session still has cached."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 3500.0  # waited this long: served in arrival order ahead of the rest


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # prompt blocks, insertion-ordered: oldest idle first
        self.idle_out = {}  # output blocks
        self.sess_cached = {}  # session -> prompt blocks it computed still in cache

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output:
            s = block.session
            self.sess_cached[s] = self.sess_cached.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output:
            self.sess_cached[block.session] -= 1
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        if len(victims) < n:
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        old, rest = [], []
        bs, sc = self.block_size, self.sess_cached
        for i, w in enumerate(waiting):
            if now - w.first_seen >= AGE_MS:
                old.append(i)
            else:
                rest.append((max(0, w.prompt_tokens - sc.get(w.session, 0) * bs), i))
        rest.sort()
        return old + [i for _, i in rest]
