"""Eviction, strict tiers, oldest idle first inside each tier:
  0  generated-token blocks (never reused)
  1  never-hit prompt blocks of sessions with only one request seen
  2  never-hit prompt blocks of sessions known to continue
  3  blocks already hit (shared prefixes, prefixes reused across turns)
A block's tier is fixed when it turns idle.
Admission: smallest (16 ms x estimated uncached prompt tokens - ms waited) first."""
from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {}, {}, {})  # each insertion-ordered: oldest idle first
        self.req_seen = set()
        self.sess_reqs = {}  # session -> requests seen
        self.sess_res = {}   # session -> resident prompt blocks
        self.alpha = 16.0    # ms of waiting worth one uncached prompt token
        self.ev = [0, 0, 0, 0]

    def _tier(self, block):
        if block.is_output:
            return 0
        if block.hits:
            return 3
        if self.sess_reqs.get(block.session, 0) < 2:
            return 1
        return 2

    # ---- cache ----
    def on_cached(self, block, now):
        if block.request not in self.req_seen:
            self.req_seen.add(block.request)
            self.sess_reqs[block.session] = self.sess_reqs.get(block.session, 0) + 1
        if not block.is_output:
            self.sess_res[block.session] = self.sess_res.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.tiers[self._tier(block)][block.id] = None

    def on_hit(self, block, now, was_idle):
        for t in self.tiers:
            t.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output:
            s = block.session
            c = self.sess_res.get(s, 0) - 1
            if c > 0:
                self.sess_res[s] = c
            else:
                self.sess_res.pop(s, None)
        for t in self.tiers:
            t.pop(block.id, None)

    def select_victims(self, n, now):
        out = []
        for i, t in enumerate(self.tiers):
            for bid in t:
                if len(out) >= n:
                    return out
                out.append(bid)
                self.ev[i] += 1
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        res, bs, a = self.sess_res, self.block_size, self.alpha
        keys = [(max(0, w.prompt_tokens - res.get(w.session, 0) * bs) * a - (now - w.first_seen), i)
                for i, w in enumerate(waiting)]
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"ev_by_tier": self.ev}
