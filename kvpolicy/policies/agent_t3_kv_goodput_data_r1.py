"""Tiered LRU with per-tier age credit.

Generated blocks go first (never reused). Prompt blocks fall into tiers:
  cold    never hit, from a session that has sent one request (~88% of
          sessions never send another)
  multi   never hit, from a session that has sent two or more requests
          (those sessions usually continue)
  shared  already reused at least once (shared prefixes, earlier turns)
Each tier is an insertion-ordered dict (oldest idle first; a request's tail
before its head). A tier's blocks are treated as if they had turned idle
`credit` seconds later; the victim is the oldest adjusted block across tier
heads, so each call is O(victims * tiers).
"""
from kvpolicy.api import Policy as Base

TIERS = ("out", "cold", "multi", "shared", "popular")


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, multi_s=30.0, shared_s=60.0,
                 popular=3, popular_s=300.0, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}
        self.popular = popular
        self.tiers = [({}, 0.0), ({}, multi_s * 1000.0), ({}, shared_s * 1000.0),
                      ({}, popular_s * 1000.0)]
        self.where = {}  # id -> tier dict
        self.reqs = {}  # session -> set of requests that computed blocks
        self.n = [0, 0, 0, 0, 0]  # evictions: out, cold, multi, shared, popular
        self.hs = [0, 0, 0, 0, 0, 0]  # idle hits: same tiers, then busy hits
        self.cut = {}  # request -> shallowest depth of its evicted prompt blocks
        self.by_req = {}  # request -> {id: depth} of its idle, still reachable blocks
        self.req_of = {}  # id -> request, for blocks in by_req
        self.n_dead = 0

    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            r = self.reqs.get(s)
            if r is None:
                self.reqs[s] = r = set()
            r.add(block.request)

    def on_idle(self, block, now):
        cut = self.cut.get(block.request)
        if block.is_output or (cut is not None and block.depth > cut):
            d = self.out  # never reused, or unreachable behind an evicted block
        elif block.hits >= self.popular:
            d = self.tiers[3][0]
        elif block.hits > 0:
            d = self.tiers[2][0]
        elif block.session is not None and len(self.reqs.get(block.session, ())) >= 2:
            d = self.tiers[1][0]
        else:
            d = self.tiers[0][0]
        d[block.id] = now
        self.where[block.id] = d
        if d is not self.out:
            r = block.request
            mine = self.by_req.get(r)
            if mine is None:
                self.by_req[r] = mine = {}
            mine[block.id] = block.depth
            self.req_of[block.id] = r

    def _drop(self, bid):
        d = self.where.pop(bid, None)
        if d is not None:
            d.pop(bid, None)
        r = self.req_of.pop(bid, None)
        if r is not None:
            mine = self.by_req[r]
            del mine[bid]
            if not mine:
                del self.by_req[r]
        return d

    def on_hit(self, block, now, was_idle):
        d = self._drop(block.id)
        if d is None:
            self.hs[-1] += 1
        elif d is self.out:
            self.hs[0] += 1
        else:
            for i, (t, _) in enumerate(self.tiers):
                if t is d:
                    self.hs[i + 1] += 1

    def on_evicted(self, block, now):
        self._drop(block.id)
        if block.is_output:
            return
        r = block.request
        cut = self.cut.get(r)
        if cut is not None and block.depth >= cut:
            return
        self.cut[r] = block.depth
        # this request's deeper blocks can no longer be reached: evict them next
        mine = self.by_req.get(r)
        if mine:
            where, out = self.where, self.out
            for bid, depth in list(mine.items()):
                if depth > block.depth:
                    d = where[bid]
                    out[bid] = d.pop(bid)
                    where[bid] = out
                    del mine[bid]
                    del self.req_of[bid]
                    self.n_dead += 1
            if not mine:
                del self.by_req[r]

    def select_victims(self, n, now):
        victims, where, out = [], self.where, self.out
        while out and len(victims) < n:
            bid = next(iter(out))
            del out[bid]
            del where[bid]
            victims.append(bid)
            self.n[0] += 1
        tiers = self.tiers
        while len(victims) < n:
            best = None
            for i, (d, credit) in enumerate(tiers):
                if d:
                    bid = next(iter(d))
                    t = d[bid] + credit
                    if best is None or t < best[0]:
                        best = (t, i, d, bid)
            if best is None:
                break
            _, i, d, bid = best
            del d[bid]
            del where[bid]
            victims.append(bid)
            self.n[i + 1] += 1
        return victims

    def stats(self):
        return {
            "evicted": dict(zip(TIERS, self.n)),
            "idle_hits": dict(zip(TIERS + ("busy",), self.hs)),
            "sessions": len(self.reqs),
            "demoted_unreachable": self.n_dead,
        }
