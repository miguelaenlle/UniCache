"""Joint policy (behaves as submissions 16/21/25; measurement code removed in 29).

Eviction, in tiers, least recently idle first within a tier:
  0  generated-token blocks (never reused)
  1  prompt blocks of sessions seen with one request only (most never return)
  2  prompt blocks of multi-request sessions, or blocks already hit before
The tier is fixed when the block turns idle.

Admission: preempted and first-of-session requests first, then later turns, each in
arrival order. A later turn that has waited GUARD_MS joins the front group (sub 15/16).
"""
from kvpolicy.api import Policy as Base

MULTI = 2      # sessions with this many requests are expected to return
HITS = True    # blocks already hit also go to the protected tier (off: +0.6% mean, sub 17)
GUARD_MS = 16000.0  # tail guard: a later turn that waited this long is not passed over
# Tried and dropped: guard 4 s (18), aged ahead of first-of-session at 8 s / 12 s (27, 28),
# tier 2 by predicted next use (26).


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {}, {})  # block id -> None, insertion-ordered
        self.where = {}            # idle block id -> tier
        self.sess_last = {}        # session -> last request that cached a prompt block
        self.sess_nreq = {}        # session -> requests seen caching prompt blocks
        self.sess_adm = {}         # session -> requests admitted
        self.waiting = {}          # waiting request -> session (last order call)
        self.evicted = [0, 0, 0]

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None:
            return
        if self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_nreq[s] = self.sess_nreq.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            t = 0
        elif (HITS and block.hits > 0) or self.sess_nreq.get(block.session, 0) >= MULTI:
            t = 2
        else:
            t = 1
        self.tiers[t][block.id] = None
        self.where[block.id] = t

    def on_hit(self, block, now, was_idle):
        t = self.where.pop(block.id, None)
        if t is not None:
            del self.tiers[t][block.id]

    def on_evicted(self, block, now):
        t = self.where.pop(block.id, None)
        if t is not None:
            del self.tiers[t][block.id]
            self.evicted[t] += 1

    def select_victims(self, n, now):
        victims = []
        for t in (0, 1, 2):
            for bid in self.tiers[t]:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        # requests that left the queue since the last call were admitted
        cur = {w.request: w.session for w in waiting}
        for r, s in self.waiting.items():
            if r not in cur and s is not None:
                self.sess_adm[s] = self.sess_adm.get(s, 0) + 1
        self.waiting = cur
        n = len(waiting)
        if n < 2:
            return list(range(n))
        first, later = [], []
        for i, w in enumerate(waiting):
            s = w.session
            if (w.preempted or s is None or not self.sess_adm.get(s)
                    or now - w.first_seen >= GUARD_MS):
                first.append(i)
            else:
                later.append(i)
        return first + later

    def stats(self):
        return {"evicted_by_tier": self.evicted, "sessions": len(self.sess_nreq)}
