"""Output blocks first, then prompt blocks by recency adjusted for think time.

A prompt block's key is the time it turned idle minus K times its session's
estimated gap between turns (EWMA of observed gaps; sessions without one use
the global average). Sessions that come back quickly earn more per block-second
of cache than slow ones, so the slow ones age out sooner. Ties keep the
engine's order (a request's tail before its head).
"""
import heapq

from kvpolicy.api import Policy as Base

K = 1.0
DEFAULT_GAP = 150000.0  # ms, for sessions with no observed gap yet
ALPHA = 0.5


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.live = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.last_req = {}   # session -> last request id seen
        self.last_idle = {}  # session -> time its blocks last turned idle
        self.gap = {}        # session -> EWMA gap between turns, ms
        self.ggap = 15000.0  # global EWMA gap
        self.st = {"gaps": 0}

    def on_cached(self, block, now):
        s = block.session
        if s is None or self.last_req.get(s) == block.request:
            return
        self.last_req[s] = block.request
        t = self.last_idle.get(s)
        if t is not None:
            g = now - t
            old = self.gap.get(s)
            self.gap[s] = g if old is None else old + ALPHA * (g - old)
            self.ggap += 0.02 * (g - self.ggap)
            self.st["gaps"] += 1

    def on_idle(self, block, now):
        if block.is_output:
            key = -1e18
        else:
            s = block.session
            self.last_idle[s] = now
            key = now - K * self.gap.get(s, DEFAULT_GAP)
        self.seq += 1
        self.live[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.live.pop(block.id, None)

    def on_evicted(self, block, now):
        self.live.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, live = [], self.heap, self.live
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                victims.append(bid)
        return victims

    def stats(self):
        d = dict(self.st)
        d["ggap_ms"] = round(self.ggap)
        gs = sorted(self.gap.values())
        if gs:
            d["gap_p10_p50_p90"] = [round(gs[len(gs) * q // 10]) for q in (1, 5, 9)]
        return d
