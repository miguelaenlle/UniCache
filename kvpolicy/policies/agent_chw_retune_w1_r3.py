"""Output blocks evicted first, then LRU; admission is shortest estimated prefill
first (prompt minus the session's cached prompt blocks), with aging and a hard
wait cap so the tail does not grow."""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_S = 0.0   # one second of waiting is worth this many prompt tokens
WAIT_CAP_MS = 500000.0 # past this, requests go first in arrival order


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.idle = {}       # idle prompt blocks, oldest first
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.cached = {}     # id -> session for prompt blocks in cache
        self.n_capped = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.cached[block.id] = block.session
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        s = self.cached.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        out = []
        for src in (self.idle_out, self.idle):
            for bid in src:
                if len(out) >= n:
                    return out
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        capped, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if age >= WAIT_CAP_MS:
                capped.append((w.first_seen, i))
                continue
            cost = w.prompt_tokens - w.computed_tokens
            if w.session is not None:
                cost -= sb.get(w.session, 0) * bs
            if cost < bs:
                cost = bs
            rest.append((cost - AGE_TOKENS_PER_S * age / 1000.0, i))
        self.n_capped += len(capped)
        capped.sort()
        rest.sort()
        return [i for _, i in capped] + [i for _, i in rest]

    def stats(self):
        return {"capped_entries": self.n_capped}
