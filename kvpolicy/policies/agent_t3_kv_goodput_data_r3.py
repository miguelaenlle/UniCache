"""Output blocks first, then prompt blocks by idle time plus a protection bonus.

The bonus (in ms, added to idle_since) grows with how likely the block is to
be reused: blocks already shared (hits > 0), blocks of sessions that have sent
several requests, and shallow blocks (common system prompts).
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

OUTPUT_KEY = -1e18
BONUS_HIT = 60_000.0
BONUS_HOT = 600_000.0
HOT_HITS = 5
BONUS_MULTI = 15_000.0
BONUS_SHALLOW = 1.0
SHALLOW_DEPTH = 8
USE_GHOST = False
TAIL_BLOCKS = 2
PENALTY_TAIL = 40_000.0
LONG_REQ = 48
SHORT_REQ = 16
BONUS_LONG = 0.0
TAIL_MULTI = False


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.cls = {}   # id -> class tag at idle time (for stats)
        self.seq = 0
        self.sess_reqs = defaultdict(set)
        self.n_idle = defaultdict(int)
        self.n_reuse = defaultdict(int)
        self.wait = defaultdict(list)
        self.evicted = {}
        self.n_ev = defaultdict(int)
        self.n_back = defaultdict(int)
        self.back_gap = defaultdict(list)
        self.req_start = {}
        self.popular = set()
        self.req_end = {}

    def on_cached(self, block, now):
        ev = self.evicted.pop(block.hash, None)
        if ev is not None and USE_GHOST:
            self.popular.add(block.id)
        if ev is not None:
            c, t, sess = ev
            same = "same" if sess == block.session else "other"
            self.n_back[c] += 1
            self.n_back[same] += 1
            self.back_gap[c[:5]].append((now - t) / 1000.0)
        if block.session is not None:
            self.sess_reqs[block.session].add(block.request)
        if not block.is_output:
            r = block.request
            s = self.req_start.get(r)
            if s is None or block.depth < s:
                self.req_start[r] = block.depth
            if block.depth > self.req_end.get(r, -1):
                self.req_end[r] = block.depth

    def on_hit(self, block, now, was_idle):
        if was_idle:
            c = self.cls.get(block.id)
            if c is not None:
                self.n_reuse[c] += 1
                w = (now - block.idle_since) / 1000.0 if block.idle_since is not None else -1
                self.wait[c[:5]].append(w)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.popular.discard(block.id)
        c = self.cls.pop(block.id, None)
        if c is not None and c != "out":
            self.n_ev[c] += 1
            self.evicted[block.hash] = (c, now, block.session)

    def on_idle(self, block, now):
        if block.is_output:
            key = OUTPUT_KEY + now
            c = "out"
        else:
            nreq = len(self.sess_reqs.get(block.session, ())) if block.session is not None else 0
            hit = block.hits > 0 or block.id in self.popular
            shallow = block.depth < SHALLOW_DEPTH
            key = now
            if block.hits >= HOT_HITS:
                key += BONUS_HOT
            elif hit:
                key += BONUS_HIT
            if nreq >= 2:
                key += BONUS_MULTI
            if shallow:
                key += BONUS_SHALLOW
            if (nreq <= 1 or TAIL_MULTI) and not hit:
                e = self.req_end.get(block.request, block.depth)
                if e - block.depth < TAIL_BLOCKS:
                    key -= PENALTY_TAIL
                if e >= LONG_REQ:
                    key += BONUS_LONG
                elif e < SHORT_REQ:
                    key -= BONUS_LONG
            hb = 0 if block.hits == 0 else 1 if block.hits == 1 else 2 if block.hits < 5 else 3
            db = 0 if block.depth < 8 else 1 if block.depth < 32 else 2
            c = "h%d_m%d_d%d" % (hb, min(nreq, 3), db)
            if hb == 0 and nreq == 1:
                e = self.req_end.get(block.request, block.depth)
                t = e - block.depth
                tb = 0 if t < 2 else 1 if t < 8 else 2 if t < 32 else 3
                lb = 0 if e < 16 else 1 if e < 48 else 2
                c = "h0_m1_L%d_t%d" % (lb, tb)
        self.cls[block.id] = c
        self.n_idle[c] += 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        out = {c: [self.n_idle[c], self.n_reuse[c], self.n_ev[c], self.n_back[c]]
               for c in sorted(self.n_idle)}
        out["same"] = self.n_back["same"]
        out["other"] = self.n_back["other"]
        for c, ws in self.back_gap.items():
            ws.sort()
            k = len(ws)
            out["gap_" + c] = [k, ws[k // 4], ws[k // 2], ws[3 * k // 4], ws[9 * k // 10]]
        for c, ws in list(self.wait.items())[:0]:
            ws.sort()
            k = len(ws)
            out["wait_" + c] = [k, ws[k // 4], ws[k // 2], ws[3 * k // 4], ws[9 * k // 10]]
        return out
