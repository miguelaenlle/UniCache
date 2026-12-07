"""Eviction: generated-token blocks first (never reused), then least recently
used prompt blocks, keeping blocks of quickly returning sessions longer.
Admission: fewest uncached prompt tokens first, with aging."""
from itertools import islice

from kvpolicy.api import Policy as Base

MS_PER_TOKEN = 2.0  # a prompt token weighs as much as this many ms of waiting
THINK_MS = 120000.0  # sessions whose last gap between turns was shorter than this are protected


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # insertion-ordered: oldest idle first
        self.idle = {}  # unprotected idle prompt blocks
        self.idle_keep = {}  # id -> idle since: protected idle prompt blocks
        self.seen = set()  # requests already seen in the queue
        self.resident = {}  # session -> its prompt blocks now in cache
        self.sess_last_idle = {}  # session -> last time one of its prompt blocks went idle
        self.sess_think = {}  # session -> its latest gap between turns

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = block.session
            self.resident[s] = self.resident.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = block.session
        if s is not None:
            self.sess_last_idle[s] = now
        if block.hits > 0 or self.sess_think.get(s, THINK_MS) < THINK_MS:
            self.idle_keep[block.id] = now  # shared prefix, or a session that returns quickly
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.forget(block)

    def forget(self, block):
        bid = block.id
        self.idle.pop(bid, None)
        self.idle_out.pop(bid, None)
        self.idle_keep.pop(bid, None)

    def on_evicted(self, block, now):
        self.forget(block)
        s = block.session
        if not block.is_output and s is not None:
            n = self.resident.get(s, 0) - 1
            if n > 0:
                self.resident[s] = n
            else:
                self.resident.pop(s, None)

    def select_victims(self, n, now):
        """Output blocks, protected blocks idle > KEEP_MS, unprotected (LRU), the
        rest of the protected."""
        victims = list(islice(self.idle_out, n))
        for pool in (self.idle, self.idle_keep):
            if len(victims) >= n:
                break
            victims.extend(islice(pool, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                t = self.sess_last_idle.get(w.session)
                if t is not None:
                    self.sess_think[w.session] = now - t
        if len(waiting) < 2:
            return list(range(len(waiting)))
        res, bs = self.resident, self.block_size
        keys = [max(0, w.prompt_tokens - bs * res.get(w.session, 0)) * MS_PER_TOKEN
                - (now - w.first_seen) for w in waiting]
        return sorted(range(len(waiting)), key=lambda i: keys[i])
