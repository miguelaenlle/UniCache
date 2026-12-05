"""Joint policy: session-aware eviction + cheapest-first admission with an age cutoff.

Eviction: generated-token blocks first (never reused), then prompt blocks of
sessions with no request waiting, then those of sessions with a request
waiting; least recently idle first within each class.

Admission: the server is overloaded, so mean latency is dominated by queueing.
Requests are ordered by estimated prefill work (prompt tokens minus what the
session has cached), except that requests waiting longer than AGE_MS go first
in arrival order, which bounds the tail.
"""
from kvpolicy.api import Policy as Base

AGE_MS = 4_150_000.0
RATE = 0.0  # tokens of priority gained per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}      # idle output blocks, insertion-ordered
        self.cold = {}     # idle prompt blocks of sessions with nothing waiting
        self.hot = {}      # idle prompt blocks of sessions with a request waiting
        self.where = {}    # id -> dict it lives in
        self.sess_of = {}  # id -> session
        self.cached = {}   # session -> cached prompt blocks
        self.waiting_sessions = set()
        self.n_aged = 0
        self.max_queue = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.cached[block.session] = self.cached.get(block.session, 0) + 1
            self.sess_of[block.id] = block.session

    def on_idle(self, block, now):
        if block.is_output:
            d = self.out
        elif block.session in self.waiting_sessions:
            d = self.hot
        else:
            d = self.cold
        d[block.id] = None
        self.where[block.id] = d

    def on_hit(self, block, now, was_idle):
        d = self.where.pop(block.id, None)
        if d is not None:
            d.pop(block.id, None)

    def on_evicted(self, block, now):
        d = self.where.pop(block.id, None)
        if d is not None:
            d.pop(block.id, None)
        s = self.sess_of.pop(block.id, None)
        if s is not None:
            c = self.cached.get(s, 0) - 1
            if c > 0:
                self.cached[s] = c
            else:
                self.cached.pop(s, None)

    def select_victims(self, n, now):
        victims = []
        for d in (self.out, self.cold, self.hot):
            for bid in d:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) > self.max_queue:
            self.max_queue = len(waiting)
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        cached, bs = self.cached, self.block_size
        aged, rest = [], []
        for i, w in enumerate(waiting):
            if now - w.first_seen > AGE_MS:
                aged.append(i)
            else:
                eff = w.prompt_tokens - cached.get(w.session, 0) * bs if w.session is not None else w.prompt_tokens
                rest.append((max(eff, 0) - RATE * (now - w.first_seen), i))
        if aged:
            self.n_aged += 1
        rest.sort()
        return aged + [i for _, i in rest]

    def stats(self):
        return {"max_queue": self.max_queue, "passes_with_aged": self.n_aged}
