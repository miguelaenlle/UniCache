"""Frequency with aging (GDSF-style), output blocks first, session-aware.

Each idle prompt block gets priority L + value, where L is the priority of
the last evicted block (so old frequent blocks age out) and value grows with
the block's hits and with how likely its session is to send another request.
Generated-token blocks are never reused, so they go before any prompt block.
Ties go to the block idle longest (a request's tail before its head).
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_W = 1.5        # value per hit
HIT_CAP = 8      # hits beyond this add nothing
SESSION_W = 4.0  # value if the session already sent >= 2 requests
TIME_UNIT_S = 10.0  # if set, age by clock: one unit of value = this many seconds
GHOST_W = 0.0     # value per earlier eviction of this same prefix
GHOST_CAP = 4
GHOST_SIZE = 4      # remember this many capacities' worth of evicted hashes
DEPTH_W = 0.0      # value lost by blocks at depth >= DEPTH_MAX
DEPTH_MAX = 256


def depth_bucket(d):
    return "d<8" if d < 8 else "d<64" if d < 64 else "d<256" if d < 256 else "d>=256"


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.L = 0.0
        self.sess = {}  # session -> [last request, number of requests]
        # measurement: evicted prompt hashes -> class, and recompute counts
        self.ghost = {}  # prompt hash -> times evicted, oldest first
        self.gone = {}
        self.ev_by = {}
        self.re_by = {}
        self.re_delay = []

    def cls(self, block):
        rec = self.sess.get(block.session)
        k = 1 if rec is None else min(rec[1], 6)
        h = min(block.hits, 3)
        return "k%d h%d %s" % (k, h, depth_bucket(block.depth))

    def on_cached(self, block, now):
        if not block.is_output:
            g = self.gone.pop(block.hash, None)
            if g is not None:
                self.re_by[g[0]] = self.re_by.get(g[0], 0) + 1
                if len(self.re_delay) < 50000:
                    self.re_delay.append(now - g[1])
        s = block.session
        if s is None:
            return
        rec = self.sess.get(s)
        if rec is None:
            self.sess[s] = [block.request, 1]
        elif rec[0] != block.request:
            rec[0] = block.request
            rec[1] += 1

    def key(self, block):
        if block.is_output:
            return -1e18
        v = HIT_W * min(block.hits, HIT_CAP)
        rec = self.sess.get(block.session)
        if rec is not None and rec[1] >= 2:
            v += SESSION_W
        if block.depth >= DEPTH_MAX:
            v -= DEPTH_W
        g = self.ghost.get(block.hash)
        if g:
            v += GHOST_W * min(g, GHOST_CAP)
        if TIME_UNIT_S:
            return self.now_s + TIME_UNIT_S * v
        return self.L + v

    def on_idle(self, block, now):
        self.seq += 1
        self.now_s = now / 1000.0
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            c = self.cls(block)
            self.ev_by[c] = self.ev_by.get(c, 0) + 1
            self.gone[block.hash] = (c, now)
            ghost = self.ghost
            g = ghost.pop(block.hash, 0)
            ghost[block.hash] = g + 1
            if len(ghost) > GHOST_SIZE * self.capacity_blocks:
                del ghost[next(iter(ghost))]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                if k > -1e17:
                    self.L = k
        return victims

    def stats(self):
        out = {"L": round(self.L, 2)}
        for c in sorted(self.ev_by):
            e = self.ev_by[c]
            r = self.re_by.get(c, 0)
            out[c] = "evicted %d recomputed %d (%.2f)" % (e, r, r / e)
        d = sorted(self.re_delay)
        if d:
            out["recompute_delay_s"] = [round(d[int(len(d) * q)] / 1000, 1) for q in (0.1, 0.5, 0.9)]
        return out
