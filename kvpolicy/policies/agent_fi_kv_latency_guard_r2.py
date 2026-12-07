"""LRU shifted by the chance that a block is reused soon.

Blocks that are not held by a request survive only a second or two before
eviction, so what matters is whether their session sends its next request
within a few seconds. Session gaps are bimodal (tool-call loops under a
second, human turns of 10-30 s) and a session tends to keep its kind: a short
gap is followed by a short one ~88% of the time, a long by a long ~83%. A
session seen once comes back at all only ~14% of the time.

A block's key is the time it turned idle plus D * P(next gap is short), where P
comes from the class of the session's last gap (learned online from these
transitions). Blocks reused at short intervals (prefixes shared across
sessions) count as short. Generated-token blocks are never reused and go first.
The smallest key leaves first; keys are fixed at idle time, so blocks of
sessions that have ended age out as in LRU. Blocks of a request turn idle tail
first, so ties evict a prompt's tail before its head.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}              # id -> stamp of the live heap entry
        self.seq = 0
        self.short = 3000.0         # a gap below this (ms) is "short"
        self.D = 2500.0            # ms of extra life for a sure short return
        self.alpha = 0.5
        self.learn = False
        # transition counts with priors measured on the training traffic
        w = 20.0
        self.n = {"SS": 0.88 * w, "SL": 0.12 * w, "LS": 0.17 * w, "LL": 0.83 * w}
        self.first_s = 0.10 * w     # sessions whose first gap was short
        self.sessions = w           # sessions seen
        self.p = {None: 0.10, "S": 0.88, "L": 0.17}
        self.sess_req = {}          # session -> latest request id
        self.sess_idle = {}         # session -> last time one of its blocks idled
        self.sess_cls = {}          # session -> class of its last gap
        self.last_use = {}          # block id -> last time computed or reused
        self.reuse = {}             # block id -> EMA of reuse intervals

    def key(self, block, now):
        if block.is_output:
            return now - 1e9
        p = self.p[self.sess_cls.get(block.session)]
        r = self.reuse.get(block.id)
        if r is not None and r < self.short:
            p = max(p, self.p["S"])
        return now + self.D * p

    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output or self.sess_req.get(s) == block.request:
            return
        if s not in self.sess_req:
            self.sessions += 1
        elif s in self.sess_idle:
            cls = "S" if now - self.sess_idle[s] < self.short else "L"
            prev = self.sess_cls.get(s)
            if prev is None:
                if cls == "S":
                    self.first_s += 1
            else:
                self.n[prev + cls] += 1
            self.sess_cls[s] = cls
            n = self.n
            if self.learn:
                self.p["S"] = n["SS"] / (n["SS"] + n["SL"])
                self.p["L"] = n["LS"] / (n["LS"] + n["LL"])
        if self.learn:
            self.p[None] = self.first_s / self.sessions
        self.sess_req[s] = block.request

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_idle[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        bid = block.id
        self.idle.pop(bid, None)
        iv = now - self.last_use.get(bid, block.cached_at)
        old = self.reuse.get(bid)
        self.reuse[bid] = iv if old is None else self.alpha * iv + (1 - self.alpha) * old
        self.last_use[bid] = now

    def on_evicted(self, block, now):
        bid = block.id
        self.idle.pop(bid, None)
        self.last_use.pop(bid, None)
        self.reuse.pop(bid, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims

    def stats(self):
        d = {k: round(v, 1) for k, v in self.n.items()}
        d.update({"p_" + str(k): round(v, 3) for k, v in self.p.items()})
        d["sessions"] = self.sessions
        return d
