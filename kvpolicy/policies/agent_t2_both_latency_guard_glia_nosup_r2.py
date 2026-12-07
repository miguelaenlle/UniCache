"""Joint policy. Eviction, each tier least recently used: generated-token blocks
(never reused) and un-hit prompt blocks of sessions seen once, then the rest.
Admission: first turns before follow-ups unless a follow-up has waited max_wait."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # insertion-ordered: oldest idle first
        self.idle_one = {}  # output blocks, and prompt blocks of sessions seen once, never hit
        self.sess_seen = {}  # session -> request ids that cached blocks
        self.max_wait = 10000.0  # ms after which a follow-up is no longer deferred

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None:
            self.sess_seen.setdefault(block.session, set()).add(block.request)

    def on_idle(self, block, now):
        if block.is_output or (block.hits == 0 and len(self.sess_seen.get(block.session, ())) <= 1):
            self.idle_one[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_one.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_one.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_one, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        # First turns (sessions with no cached history) before follow-ups,
        # unless a follow-up has waited longer than max_wait ms.
        seen, mw = self.sess_seen, self.max_wait
        def key(i):
            w = waiting[i]
            if now - w.first_seen > mw:
                return (0, i)
            return (1 if w.session in seen else 0, i)
        return sorted(range(len(waiting)), key=key)
