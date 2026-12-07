"""Tiered eviction: generated-token blocks first, then prompt blocks of sessions
seen only once, then everything else; least recently used within a tier.
Queue ordered by estimated uncached prompt work, with aging."""
from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = [{}, {}, {}]  # each insertion-ordered: oldest idle first
        self.where = {}            # block id -> tier it is idle in
        self.sess_reqs = {}        # session -> set of request ids seen
        self.sess_blocks = {}      # session -> set of depths cached
        self.sess_last = {}        # session -> last cached_at
        self.age_ms = params.get("age_ms", 4000.0)
        self.wk = params.get("wk", 0.5)
        self.waiting_sessions = set()
        self.hit_tier = [0, 0, 0]
        self.idle_tier = [0, 0, 0]
        self.gaps = []

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            r = self.sess_reqs.get(s)
            if r is None:
                r = self.sess_reqs[s] = set()
            if block.request not in r:
                if r and len(self.gaps) < 5000:
                    self.gaps.append(now - self.sess_last[s])
                r.add(block.request)
            self.sess_last[s] = now
            self.sess_blocks.setdefault(s, set()).add(block.depth)

    def tier(self, block):
        if block.is_output:
            return 0
        if block.hits > 0:
            return 2
        s = block.session
        if s is None or len(self.sess_reqs.get(s, ())) <= 1:
            return 1
        return 2

    def on_idle(self, block, now):
        t = self.tier(block)
        self.tiers[t][block.id] = block.session
        self.where[block.id] = t
        self.idle_tier[t] += 1

    def on_hit(self, block, now, was_idle):
        t = self.where.pop(block.id, None)
        if t is not None:
            del self.tiers[t][block.id]
            self.hit_tier[t] += 1

    def on_evicted(self, block, now):
        t = self.where.pop(block.id, None)
        if t is not None:
            del self.tiers[t][block.id]
        s = block.session
        if s is not None and not block.is_output:
            d = self.sess_blocks.get(s)
            if d is not None:
                d.discard(block.depth)

    def select_victims(self, n, now):
        # blocks of sessions with a request waiting in the queue go last
        victims = []
        held = []
        ws = self.waiting_sessions
        for tier in self.tiers:
            for bid, s in tier.items():
                if len(victims) >= n:
                    return victims
                if s in ws:
                    held.append(bid)
                else:
                    victims.append(bid)
        for bid in held:
            if len(victims) >= n:
                break
            victims.append(bid)
        return victims

    def cached_prefix(self, session):
        s = self.sess_blocks.get(session)
        if not s:
            return 0
        d = 0
        while d in s:
            d += 1
        return d

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        age = self.age_ms
        wk = self.wk
        keys = []
        for i, w in enumerate(waiting):
            work = w.prompt_tokens
            if wk and w.session is not None:
                work -= min(self.cached_prefix(w.session) * bs, w.prompt_tokens)
            wait = now - w.first_seen
            keys.append((work * wk - wait * (1.0 + wait / age), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        g = sorted(self.gaps)
        q = [g[int(len(g) * p)] for p in (0.1, 0.5, 0.9, 0.99)] if g else []
        return {"hit_tier": self.hit_tier, "idle_tier": self.idle_tier,
                "gap_q": q, "sessions": len(self.sess_reqs)}
