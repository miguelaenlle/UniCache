"""Eviction: dead blocks first (prompt blocks past the point where their session's
newest prompt diverged), then least recently used plain blocks, then least recently
used favoured blocks (prompt blocks of a session past its first request), keeping
the blocks of sessions that have a request waiting in the queue for last. Sessions
whose typical gap between requests exceeds SLOW never get favoured blocks.
Admission: smallest estimated uncached prompt first; requests waiting longer
than AGE first, in arrival order."""
from kvpolicy.api import Policy as Base

AGE = 2000.0  # ms waiting before a request is served first come first served
SLOW = 60000.0  # ms: sessions whose typical gap between requests exceeds this are demoted


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # dead idle blocks, insertion-ordered
        self.idle_a = {}    # id -> session, plain, oldest first
        self.idle_b = {}    # same, favoured blocks
        self.sess_idle = {}  # session -> {id: (depth, request)} idle prompt blocks
        self.sess_req = {}   # session -> newest request seen caching a block
        self.sess_n = {}     # session -> requests seen caching a block
        self.waiting_sessions = set()
        self.last_idle = {}  # session -> when its last prompt block turned idle
        self.gap = {}        # session -> EWMA of idle-to-next-request gap, ms

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None or self.sess_req.get(s) == block.request:
            return
        self.sess_req[s] = block.request
        self.sess_n[s] = self.sess_n.get(s, 0) + 1
        li = self.last_idle.get(s)
        if li is not None:
            g = now - li
            old = self.gap.get(s)
            self.gap[s] = g if old is None else 0.5 * (old + g)
        d = block.depth
        si = self.sess_idle.get(s)
        if not si:
            return
        dead = [bid for bid, (dep, req) in si.items() if dep >= d and req != block.request]
        for bid in dead:
            del si[bid]
            self.idle_a.pop(bid, None)
            self.idle_b.pop(bid, None)
            self.idle_out[bid] = None

    def on_idle(self, block, now):
        s = block.session
        if block.is_output:
            self.idle_a[block.id] = s
            return
        self.last_idle[s] = now
        if self.gap.get(s, 0.0) <= SLOW and self.sess_n.get(s, 0) >= 2:
            self.idle_b[block.id] = s
        else:
            self.idle_a[block.id] = s
        if s is not None:
            si = self.sess_idle.get(s)
            if si is None:
                si = self.sess_idle[s] = {}
            si[block.id] = (block.depth, block.request)

    def _drop(self, block, now):
        b = block.id
        self.idle_a.pop(b, None)
        self.idle_b.pop(b, None)
        self.idle_out.pop(b, None)
        si = self.sess_idle.get(block.session)
        if si is not None:
            si.pop(b, None)
            if not si:
                del self.sess_idle[block.session]

    def on_hit(self, block, now, was_idle):
        self._drop(block, now)

    def on_evicted(self, block, now):
        self._drop(block, now)

    def select_victims(self, n, now):
        v = []
        for bid in self.idle_out:
            v.append(bid)
            if len(v) >= n:
                return v
        ws = self.waiting_sessions
        held = []
        for tier in (self.idle_a, self.idle_b):
            for bid, s in tier.items():
                if s is not None and s in ws:
                    held.append(bid)
                    continue
                v.append(bid)
                if len(v) >= n:
                    return v
        v.extend(held[:n - len(v)])
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        si = self.sess_idle
        bs = self.block_size
        keys = []
        for i, w in enumerate(waiting):
            c = si.get(w.session)
            miss = w.prompt_tokens - (bs * len(c) if c else 0)
            aged = now - w.first_seen > AGE
            keys.append((0 if aged else 1, w.first_seen if aged else miss, i))
        keys.sort()
        return [k[2] for k in keys]
