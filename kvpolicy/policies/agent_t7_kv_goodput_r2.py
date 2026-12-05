"""Session-aware eviction by predicted time to next turn.

Output blocks go first (never reused). Prompt blocks are grouped by session;
each session predicts its next turn from an EWMA of its log inter-turn gaps
(consecutive gaps are strongly correlated in this traffic). On eviction we
drop blocks from the session whose next turn is expected furthest away,
deepest block first so the remaining prefix stays usable. A session that is
overdue is treated as likely finished: its expected wait grows with its idle
time.
"""
import heapq
import math
from itertools import islice

from kvpolicy.api import Policy as Base

PRIOR_LOG_GAP = math.log(20000.0)   # first gap, no history
ALPHA = 0.7                     # EWMA weight of the newest gap
V = 0.0                          # weight of session footprint (idle blocks)
BELADY = True
EARLY_STALE = True
OVERDUE = 4.0                      # overdue session: expected wait = OVERDUE * idle time
SCALE = 1.0                       # predicted gap = SCALE * exp(mu)
W = 0.0                           # weight of predicted log gap vs log idle time
P = 0.0                            # weight of log fraction of the release still cached


class Sess:
    __slots__ = ("mu", "n", "last_end", "req", "heap", "count", "rel", "ev")

    def __init__(self):
        self.rel = 0
        self.ev = 0
        self.mu = PRIOR_LOG_GAP
        self.n = 0
        self.last_end = None
        self.req = None
        self.heap = []
        self.count = 0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}
        self.idle = {}       # id -> (stamp, Sess)
        self.sess = {}
        self.seq = 0
        self.calls = 0
        self.stale = []
        self.nstale = 0

    def _s(self, block, now, start=True):
        s = self.sess.get(block.session)
        if s is None:
            s = self.sess[block.session] = Sess()
        if start and not s.req:
            # first hit or new block since the last release: a new turn
            s.req = True
            if EARLY_STALE and s.heap:
                # blocks the new prompt does not hit stay in the old heap;
                # entries it does hit become invalid when popped
                st = self.stale
                for ent in s.heap:
                    heapq.heappush(st, ent)
                s.heap = []
            if s.last_end is not None:
                lg = math.log(max(now - s.last_end, 100.0))
                s.mu = lg if s.n == 0 else (1 - ALPHA) * s.mu + ALPHA * lg
                s.n += 1
        return s

    def on_cached(self, block, now):
        self._s(block, now)

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        s = self._s(block, now, False)
        if s.last_end is None or now > s.last_end:
            s.req = False
            # a new release: what is still idle from before is not part of
            # the latest prompt (entries re-idled by this release go stale)
            st = self.stale
            for ent in s.heap:
                heapq.heappush(st, ent)
            s.heap = []
            s.last_end = now
            s.rel = s.ev = 0
        s.rel += 1
        self.seq += 1
        self.idle[block.id] = (block.stamp, s)
        s.count += 1
        heapq.heappush(s.heap, (self.seq, block.id, block.stamp))

    def _drop(self, bid):
        self.out.pop(bid, None)
        e = self.idle.pop(bid, None)
        if e is not None:
            e[1].count -= 1

    def on_hit(self, block, now, was_idle):
        self._s(block, now)
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def _wait(self, s, now):
        e = now - s.last_end
        if BELADY:
            return (math.log(max(SCALE * math.exp(s.mu) - e, OVERDUE * e, 1.0))
                    + V * math.log(max(s.rel, 1)))
        frac = max(s.rel - s.ev, 1) / max(s.rel, 1)
        return (math.log(max(e, 1.0)) + W * s.mu + V * math.log(s.count)
                + P * math.log(frac))

    def select_victims(self, n, now):
        self.calls += 1
        v = list(islice(self.out, n))
        if len(v) >= n:
            return v
        idle, st = self.idle, self.stale
        while st and len(v) < n:
            _, bid, stamp = heapq.heappop(st)
            e = idle.get(bid)
            if e is not None and e[0] == stamp:
                del idle[bid]
                e[1].count -= 1
                self.nstale += 1
                v.append(bid)
        if len(v) >= n:
            return v
        cands = [(self._wait(s, now), i, s) for i, s in enumerate(self.sess.values()) if s.count > 0]
        cands.sort(reverse=True, key=lambda t: (t[0], t[1]))
        for _, _, s in cands:
            h = s.heap
            while h and len(v) < n:
                _, bid, stamp = heapq.heappop(h)
                e = idle.get(bid)
                if e is not None and e[0] == stamp:
                    del idle[bid]
                    s.count -= 1
                    s.ev += 1
                    v.append(bid)
            if len(v) >= n:
                break
        return v

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.sess), "stale_evicted": self.nstale}
