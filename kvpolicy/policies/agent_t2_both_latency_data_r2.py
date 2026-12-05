"""Joint policy: tiered eviction that protects sessions likely to return,
and shortest-uncached-work-first admission.

Eviction tiers (lowest evicted first, least recently idle first within a tier):
  0  generated-token blocks (never reused)
  1  prompt blocks of sessions that have sent one request, never hit
  2  prompt blocks of sessions with 2..LONG_SESSION-1 requests
  3  prompt blocks of sessions with LONG_SESSION+ requests
  4  shallow prompt blocks hit often (shared prefixes)
Tier 2 and 3 blocks idle for longer than DEAD_MS[tier] go before tier 1: their
session has most likely ended. Idle blocks of sessions with a request waiting
in the queue are taken only when nothing else is left.

Admission: sort by the prompt tokens a request still has to compute, after
subtracting the session's cached prefix (estimated from resident blocks).
"""
from kvpolicy.api import Policy as Base

HOT_HITS = 3
HOT_DEPTH = 32
LONG_SESSION = 10
DEAD_MS = {2: 300000.0, 3: 120000.0}
CACHED_WEIGHT = 0.0
MAX_RUNNING = 32
BATCH_SLOTS = 4 # admit only once this many slots are free...
BATCH_WAIT_MS = 300.0
RELEASE_TOKENS = 4096# ...or the admittable prefill is already this large  # ...or a slot has been free this long  # cost of a cached prompt token, relative to an uncached one


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = [{} for _ in range(5)]  # id -> (idle since, session), oldest first
        self.where = {}         # idle id -> tier
        self.sess_reqs = {}     # session -> set of request ids seen
        self.resident = {}      # session -> resident prompt blocks
        self.hole = {}          # session -> smallest evicted prompt depth
        self.waiting_sessions = set()
        self.evicted_by_tier = [0] * 6
        self.free_since = None  # when a slot first became free while holding
        self.held = 0

    # ---- cache ----
    def _tier(self, b):
        if b.is_output:
            return 0
        s = b.session
        nreq = len(self.sess_reqs.get(s, ())) if s is not None else 0
        if b.hits == 0 and nreq <= 1:
            return 1
        if b.hits >= HOT_HITS and b.depth < HOT_DEPTH:
            return 4
        if nreq >= LONG_SESSION:
            return 3
        return 2

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        reqs.add(block.request)
        if not block.is_output:
            self.resident[s] = self.resident.get(s, 0) + 1
            if self.hole.get(s) == block.depth:
                del self.hole[s]

    def on_idle(self, block, now):
        t = self._tier(block)
        self.where[block.id] = t
        self.tiers[t][block.id] = (now, block.session)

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
            self.resident[s] = self.resident.get(s, 1) - 1
            h = self.hole.get(s)
            if h is None or block.depth < h:
                self.hole[s] = block.depth

    def select_victims(self, n, now):
        victims, chosen = [], set()
        ws, tiers, ev = self.waiting_sessions, self.tiers, self.evicted_by_tier

        def take(t, protect, max_since=None):
            for bid, (since, s) in tiers[t].items():
                if len(victims) >= n:
                    return
                if max_since is not None and since > max_since:
                    return
                if bid in chosen or (protect and s in ws):
                    continue
                chosen.add(bid)
                victims.append(bid)
                ev[t] += 1

        take(0, False)
        for t, dead in DEAD_MS.items():
            if len(victims) < n:
                take(t, True, now - dead)
        for t in (1, 2, 3, 4):
            if len(victims) < n:
                take(t, True)
        for t in (1, 2, 3, 4):
            if len(victims) < n:
                ev[5] += 1
                take(t, False)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        resident, hole, sess_reqs = self.resident, self.hole, self.sess_reqs
        ws = set()
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            todo = w.prompt_tokens - w.computed_tokens
            if s is not None:
                ws.add(s)
                if s in sess_reqs and w.request not in sess_reqs[s]:
                    c = resident.get(s, 0)
                    h = hole.get(s)
                    if h is not None and h < c:
                        c = h
                    c = min(c * bs, todo)
                    todo -= (1.0 - CACHED_WEIGHT) * c
            keys.append((todo, i))
        self.waiting_sessions = ws
        # A pass that prefills anything costs several decode passes, mostly
        # fixed: while few slots are free, wait briefly to admit in bulk.
        order = sorted(range(len(waiting)), key=lambda i: keys[i])
        free = MAX_RUNNING - running
        k = min(free, len(waiting))
        if free > 0 and k < BATCH_SLOTS and sum(keys[i][0] for i in order[:k]) < RELEASE_TOKENS:
            if self.free_since is None:
                self.free_since = now
            if now - self.free_since < BATCH_WAIT_MS:
                self.held += 1
                return []
        self.free_since = None
        return order

    def stats(self):
        return {"evicted_by_tier": self.evicted_by_tier, "held_passes": self.held}
