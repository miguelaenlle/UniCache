"""Joint policy: output-first, then one-request-session, then LRU eviction;
admission by estimated uncached prompt tokens (shortest first), with requests
that have waited long enough served first in arrival order to protect the tail."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 15000.0  # waited longer than this: served first, FIFO


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # idle output blocks, oldest first
        self.idle_one = {}  # idle never-hit prompt blocks of one-request sessions
        self.idle = {}  # other idle prompt blocks, oldest first
        self.sess_len = {}  # session -> deepest prompt block cached + 1
        self.sess_req = {}  # session -> (last request seen, requests seen)

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None:
            return
        if block.depth + 1 > self.sess_len.get(s, 0):
            self.sess_len[s] = block.depth + 1
        last, k = self.sess_req.get(s, (None, 0))
        if last != block.request:
            self.sess_req[s] = (block.request, k + 1)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif block.hits == 0 and self.sess_req.get(block.session, (None, 0))[1] < 2:
            self.idle_one[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_one.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_one.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output and self.sess_len.get(s, 0) > block.depth:
            self.sess_len[s] = block.depth

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle_one, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        bs, sl = self.block_size, self.sess_len
        old, rest = [], []
        for i, w in enumerate(waiting):
            if now - w.first_seen > AGE_MS:
                old.append(i)
            else:
                rest.append((w.prompt_tokens - sl.get(w.session, 0) * bs, i))
        rest.sort()
        return old + [i for _, i in rest]
