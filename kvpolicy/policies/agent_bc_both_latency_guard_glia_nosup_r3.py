"""Joint policy: tiered LRU eviction, shortest-uncached-first admission with aging.

Eviction tiers (lowest evicted first, LRU within a tier):
  0  generated-token blocks, and never-hit prompt blocks of a session seen with one request
  1  prompt blocks never hit, from a multi-request session
  2  prompt blocks hit at least once
  3  prompt blocks of a session whose last return gap was under 30 s
Tier 0 goes strictly first; 1, 2 and 3 are merged by idle time, tier 2 with a
15 s head start and tier 3 with a 20 s head start."""
from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {}, {}, {})  # id -> idle since, oldest idle first
        self.where = {}             # id -> tier
        self.sess_reqs = {}         # session -> set of request ids seen (capped)
        self.n_victims = [0, 0, 0, 0]
        self.resident = {}          # session -> resident prompt blocks
        self.token_ms = params.get("token_ms", 8.0)
        self.age_sq_ms = params.get("age_sq_ms", 30000.0)  # wait w counts as w + w^2/age_sq_ms
        self.hit_head_ms = params.get("hit_head_ms", 15000.0)
        self.fast_gap_ms = params.get("fast_gap_ms", 30000.0)   # session returned within this
        self.fast_head_ms = params.get("fast_head_ms", 20000.0)  # head start for its blocks
        self.sess_gap = {}          # session -> latest idle -> next request gap, ms
        self.last_idle = {}         # session -> time a block of it last turned idle
        self.last_req = {}          # session -> latest request id

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            lr = self.last_req.get(s)
            if lr != block.request:
                self.last_req[s] = block.request
                if lr is not None:
                    li = self.last_idle.get(s)
                    if li is not None:
                        self.sess_gap[s] = now - li
            if not block.is_output:
                self.resident[s] = self.resident.get(s, 0) + 1
            r = self.sess_reqs.get(s)
            if r is None:
                self.sess_reqs[s] = {block.request}
            elif len(r) < 2:
                r.add(block.request)

    def on_idle(self, block, now):
        if block.session is not None:
            self.last_idle[block.session] = now
        if block.is_output:
            t = 0
        elif self.sess_gap.get(block.session, float("inf")) < self.fast_gap_ms:
            t = 3
        elif block.hits > 0:
            t = 2
        elif len(self.sess_reqs.get(block.session, ())) < 2:
            t = 0
        else:
            t = 1
        self.tiers[t][block.id] = now
        self.where[block.id] = t

    def _drop(self, bid):
        t = self.where.pop(bid, None)
        if t is not None:
            self.tiers[t].pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)
        s = block.session
        if s is not None and not block.is_output:
            c = self.resident.get(s, 0) - 1
            if c > 0:
                self.resident[s] = c
            else:
                self.resident.pop(s, None)

    def _merged(self):
        """Tier 0 strictly first; tiers 1, 2, 3 merged by idle time plus a
        per-tier head start. Oldest idle first within each."""
        for bid in self.tiers[0]:
            yield 0, bid
        heads = (0.0, self.hit_head_ms, self.fast_head_ms)
        its = [iter(self.tiers[t].items()) for t in (1, 2, 3)]
        cur = [next(it, None) for it in its]
        inf = float("inf")
        while True:
            j, best = -1, inf
            for i in (0, 1, 2):
                c = cur[i]
                if c is not None and c[1] + heads[i] < best:
                    j, best = i, c[1] + heads[i]
            if j < 0:
                return
            yield j + 1, cur[j][0]
            cur[j] = next(its[j], None)

    def select_victims(self, n, now):
        out = []
        for t, bid in self._merged():
            out.append(bid)
            self.n_victims[t] += 1
            if len(out) >= n:
                break
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        res, bs, a, w2 = self.resident, self.block_size, self.token_ms, self.age_sq_ms
        keys = []
        for i, w in enumerate(waiting):
            cached = res.get(w.session, 0) * bs
            unc = w.prompt_tokens - min(cached, w.prompt_tokens)
            waited = now - w.first_seen
            keys.append((unc * a - waited - waited * waited / w2, i))
        keys.sort()
        return [k[1] for k in keys]

    def stats(self):
        return {"victims_by_tier": self.n_victims}
