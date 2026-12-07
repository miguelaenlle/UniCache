"""Joint policy: eviction is least recently used; admission is first come
first served, with follow-up turns whose previous turn was short given a
head start, and requests that fit in the free cache tried before those that
do not."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}      # idle blocks, oldest first
        self.B = 600000.0   # ms head start for a follow-up whose last turn was short
        self.SHORT = 225    # output blocks (3,600 tokens, the mean output)
        self.R = 600        # blocks kept free when judging whether a prompt fits
        self.last_out = {}  # session -> output blocks of its latest request
        self.started = set()  # requests that have cached a prompt block
        self.held = 0       # blocks held by running requests

    # ---- cache ----
    def on_cached(self, block, now):
        self.held += 1
        s = block.session
        if s is None:
            return
        if block.is_output:
            self.last_out[s] = self.last_out.get(s, 0) + 1
        elif block.request not in self.started:
            self.started.add(block.request)
            self.last_out[s] = 0  # new turn started

    def on_idle(self, block, now):
        self.held -= 1
        self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.held += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        return list(islice(self.idle, n))

    # ---- queue ----
    def order(self, waiting, running, now):
        last, b, lim = self.last_out, self.B, self.SHORT
        room = (self.capacity_blocks - self.held - self.R) * self.block_size

        def key(i):
            w = waiting[i]
            o = last.get(w.session)
            k = w.first_seen - (b if o is not None and o <= lim else 0.0)
            # a request that cannot fit in the free blocks would stop admission
            return k + 1e11 if w.prompt_tokens > room else k
        return sorted(range(len(waiting)), key=key)
