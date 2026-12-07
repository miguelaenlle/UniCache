"""Session-aware eviction.

Each session's gap between requests (end of one to the start of the next) is
tracked. Idle prompt blocks sit in a few LRU lists bucketed by their session's
gap; to evict, the list heads are compared by an estimate of reuse value,
exp(-age / (c * gap)) / gap: sessions that come back often are worth keeping,
and a session long overdue has probably ended. Output blocks go first (never
reused). Within a list blocks leave tail before head, as in LRU.
"""
import math
from itertools import islice

from kvpolicy.api import Policy as Base

NB = 14  # gap buckets, by log2 of seconds


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.c = 1.5
        self.ema = 0.8
        self.pm = 1.0  # prior multiplier for sessions with no gap yet
        self.out = {}                              # idle output blocks
        self.buckets = [{} for _ in range(NB)]     # id -> (idle_t, gap)
        self.where = {}                            # id -> bucket index
        self.last_req = {}    # session -> last request id seen
        self.last_idle = {}   # session -> last time one of its blocks went idle
        self.gap = {}         # session -> EMA of think gap, ms
        self.gsum = 0.0
        self.gn = 0
        self.ev_age_sum = 0.0
        self.ev_n = 0
        self.sblocks = {}     # session -> {id: (depth, request)} cached prompt blocks
        self.dead = {}        # ids judged off every live prefix
        self.n_dead = 0
        self.wrong_dead = 0

    def _prior(self):
        return self.gsum / self.gn if self.gn else 30000.0

    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        sb = self.sblocks.get(s)
        if sb is None:
            sb = self.sblocks[s] = {}
        if self.last_req.get(s) == block.request:
            sb[block.id] = (block.depth, block.request)
            return
        self.last_req[s] = block.request
        # The new request missed at this depth: older blocks of the session
        # at this depth or deeper are off its prefix and will not be reused.
        d, out, dead = block.depth, self.out, self.dead
        for bid, (dep, req) in sb.items():
            if dep >= d and bid not in dead:
                dead[bid] = None
                b = self.where.pop(bid, None)
                if b is not None:
                    del self.buckets[b][bid]
                    out[bid] = None
        sb[block.id] = (block.depth, block.request)
        if s in self.last_idle:
            g = max(now - self.last_idle[s], 100.0)
            self.gsum += g
            self.gn += 1
            old = self.gap.get(s)
            if old is None:
                self.gap[s] = g
            else:
                self.gap[s] = self.ema * old + (1 - self.ema) * g

    def on_idle(self, block, now):
        s = block.session
        if block.is_output or block.id in self.dead:
            self.out[block.id] = None
            if s is not None and not block.is_output:
                self.last_idle[s] = now
            return
        g = None
        if s is not None:
            self.last_idle[s] = now
            g = self.gap.get(s)
        if g is None:
            g = self._prior() * self.pm
        b =min(NB - 1, max(0, int(math.log2(g / 1000.0 + 1.0))))
        self.buckets[b][block.id] = (now, g)
        self.where[block.id] = b

    def _drop(self, bid):
        if self.out.pop(bid, 0) is None:
            return
        b = self.where.pop(bid, None)
        if b is not None:
            self.buckets[b].pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)
        if self.dead.pop(block.id, 0) is None:
            self.wrong_dead += 1

    def on_evicted(self, block, now):
        self._drop(block.id)
        if self.dead.pop(block.id, 0) is None:
            self.n_dead += 1
        sb = self.sblocks.get(block.session)
        if sb is not None:
            sb.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.out, n))
        for bid in victims:
            del self.out[bid]
        buckets, c = self.buckets, self.c
        heads = [None] * NB  # (score, bid) for each non-empty bucket
        for i in range(NB):
            heads[i] = self._head(i, now, c)
        while len(victims) < n:
            best, bi = None, -1
            for i in range(NB):
                h = heads[i]
                if h is not None and (best is None or h[0] > best):
                    best, bi = h[0], i
            if bi < 0:
                break
            bid = heads[bi][1]
            t, _ = buckets[bi].pop(bid)
            del self.where[bid]
            self.ev_age_sum += now - t
            self.ev_n += 1
            victims.append(bid)
            heads[bi] = self._head(bi, now, c)
        return victims

    def _head(self, i, now, c):
        d = self.buckets[i]
        if not d:
            return None
        bid = next(iter(d))
        t, g = d[bid]
        return ((now - t) / (c * g) + math.log(g), bid)

    def stats(self):
        return {
            "gap_mean_ms": round(self._prior(), 1),
            "gaps": self.gn,
            "dead_evicted": self.n_dead,
            "dead_but_hit": self.wrong_dead,
            "evict_age_mean_ms": round(self.ev_age_sum / max(1, self.ev_n)),
            "bucket_sizes": [len(d) for d in self.buckets],
        }
