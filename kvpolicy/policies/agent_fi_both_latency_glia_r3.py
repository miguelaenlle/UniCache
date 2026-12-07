"""Joint policy: evict output blocks, then LRU never-hit prompt blocks of sessions
seen once, then LRU of the rest (already-hit blocks and returning sessions' blocks); admit by
shortest estimated uncached prompt (prompt tokens not already cached for the session),
with aging."""
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

AGING = 0.5  # tokens of priority gained per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # prompt blocks of sessions seen once, oldest idle first
        self.multi_idle = {}  # hit prompt blocks and those of sessions with >= 2 requests
        self.out_idle = {}  # idle generated-token blocks, never reused
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.sess_req = {}  # session -> last request id seen
        self.sess_nreq = defaultdict(int)  # session -> requests seen

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            return
        ss = block.session
        if ss is not None:
            self.sess_blocks[ss] += 1
            if self.sess_req.get(ss) != block.request:
                self.sess_req[ss] = block.request
                self.sess_nreq[ss] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        elif block.hits > 0 or self.sess_nreq.get(block.session, 0) >= 2:
            self.multi_idle[block.id] = None  # shared or returning: protected
        else:
            self.idle[block.id] = None

    def _drop(self, bid):
        self.idle.pop(bid, None)
        self.multi_idle.pop(bid, None)
        self.out_idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)
        if not block.is_output and block.session is not None:
            s = self.sess_blocks
            s[block.session] -= 1
            if s[block.session] <= 0:
                del s[block.session]

    def select_victims(self, n, now):
        v = list(islice(self.out_idle, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.multi_idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sb = self.sess_blocks
        keys = []
        for i, w in enumerate(waiting):
            unc = w.prompt_tokens - sb.get(w.session, 0) * bs
            keys.append((unc - AGING * (now - w.first_seen), i))
        keys.sort()
        return [k[1] for k in keys]
