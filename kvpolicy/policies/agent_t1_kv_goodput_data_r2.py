"""Session-aware LRU.

Output blocks are never reused, so they go first. Prompt blocks are ranked by
the time they turned idle plus a grace period scaled by how likely their
session is to send another request. Per sweep/profile.json, only 33% of
sessions send a second request, but after two or more requests over 90% send
another one. The key is fixed when the block turns idle. Blocks of one request
turn idle tail to head, so within a request the tail still leaves first.

The grace period also adapts to the session: it is a multiple of the session's
smoothed gap between going idle and sending its next request, clamped.
"""
import heapq

from kvpolicy.api import Policy as Base

GRACE_MS = 40000.0
GAP_REF_MS = 45000.0
F_MIN = 0.5
F_MAX = 1.5
EWMA = 0.3
P_RETURN = {1: 0.33, 2: 0.9}
P_RETURN_MANY = 0.93
P_NO_SESSION = 0.33


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp of the live heap entry
        self.seq = 0
        self.last_req = {}      # session -> last request seen
        self.nreq = {}          # session -> requests seen so far
        self.last_idle = {}     # session -> last time one of its blocks turned idle
        self.gap = {}           # session -> smoothed idle-to-next-request gap, ms

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.nreq[s] = self.nreq.get(s, 0) + 1
            t = self.last_idle.get(s)
            if t is not None:
                g = max(now - t, 0.0)
                old = self.gap.get(s)
                self.gap[s] = g if old is None else old + EWMA * (g - old)

    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        s = block.session
        if s is None:
            return now + GRACE_MS * P_NO_SESSION
        k = self.nreq.get(s, 1)
        p = P_RETURN.get(k, P_RETURN_MANY)
        g = self.gap.get(s)
        f = 1.0 if g is None else min(max(GAP_REF_MS / max(g, 1.0), F_MIN), F_MAX)
        grace = GRACE_MS * f
        return now + grace * p

    def on_idle(self, block, now):
        if block.session is not None:
            self.last_idle[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        hist = {}
        for k in self.nreq.values():
            b = "1" if k == 1 else "2" if k == 2 else "3-5" if k <= 5 else "6+"
            hist[b] = hist.get(b, 0) + 1
        gaps = sorted(self.gap.values())
        q = {}
        if gaps:
            for name, f in (("p10", 0.1), ("p50", 0.5), ("p90", 0.9)):
                q[name] = round(gaps[int(f * (len(gaps) - 1))] / 1000.0, 1)
        return {"sessions_by_requests": hist, "heap_size": len(self.heap),
                "session_gap_s": q}
