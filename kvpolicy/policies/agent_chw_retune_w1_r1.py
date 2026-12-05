"""Joint policy: output-first / hit-aware LRU eviction, and shortest-estimated-work
first admission with aging so that long requests are not starved."""
from bisect import insort
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 490000.0   # a request waiting longer than this goes ahead of fresh ones
BIG_FRAC = 0.007    # share of longest prompts allowed to wait longer
BIG_AGE_MS = 900000.0
RATE = 0.005        # tokens of priority credit per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}    # idle output blocks, oldest first
        self.idle = {}   # idle prompt blocks never reused, oldest first
        self.hot = {}    # idle prompt blocks reused at least once, oldest first
        self.sess_blocks = {}  # session -> cached prompt blocks resident
        self.n_aged = 0
        self.deadline = {}  # request -> wait after which it is promoted
        self.lens = []      # sorted prompt lengths seen
        self.n_big = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        elif block.hits >= 4:
            self.hot[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.hot.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.hot.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.hot, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        aged, rest = [], []
        bs = self.block_size
        sb = self.sess_blocks
        deadline = self.deadline
        lens = self.lens
        for i, w in enumerate(waiting):
            age = deadline.get(w.request)
            if age is None:
                # the longest prompts seen so far get a later deadline
                k = len(lens)
                big = k >= 200 and w.prompt_tokens > lens[int(k * (1.0 - BIG_FRAC))]
                insort(lens, w.prompt_tokens)
                age = BIG_AGE_MS if big else AGE_MS
                deadline[w.request] = age
                self.n_big += big
            wait = now - w.first_seen
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(w.prompt_tokens - cached, 0) + 1024
            if wait >= age:
                aged.append((cost, i))
            else:
                rest.append((cost - RATE * wait, i))
        aged.sort()
        rest.sort()
        self.n_aged += len(aged)
        return [i for _, i in aged] + [i for _, i in rest]

    def stats(self):
        return {"aged_entries": self.n_aged, "requests": len(self.deadline),
                "big": self.n_big}
