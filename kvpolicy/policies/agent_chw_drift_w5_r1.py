"""Eviction: idle blocks by idle time (LRU), but blocks that were hit or belong to a session already seen
with two requests count as idle `bonus` ms later than they are. bonus = half the measured cache turnover
time (time for the cache to evict its own size). FCFS admission."""
import heapq

from kvpolicy.api import Policy as Base

FRAC = 0.5  # head start for hit / multi-session blocks, as a share of cache turnover


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []       # (key, seq, id, stamp) for idle blocks; seq keeps a prompt's tail before its head
        self.live = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.bonus = 0.0
        self.t0 = None       # time of the first eviction
        self.n_ev = 0
        self.first_req = {}  # session -> first request id seen
        self.multi = set()   # sessions with at least two requests

    def on_cached(self, block, now):
        s = block.session
        if s is not None and s not in self.multi:
            if self.first_req.setdefault(s, block.request) != block.request:
                self.multi.add(s)

    def on_idle(self, block, now):
        protect = not block.is_output and (block.hits or block.session in self.multi)
        key = now + self.bonus if protect else now
        self.seq += 1
        self.live[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.live.pop(block.id, None)

    def on_evicted(self, block, now):
        self.n_ev += 1
        if self.t0 is None:
            self.t0 = now
        # turnover = time for the cache to evict its own size, averaged since the first eviction
        self.bonus = FRAC * self.capacity_blocks * (now - self.t0) / self.n_ev
        self.live.pop(block.id, None)

    def select_victims(self, n, now):
        v = []
        heap, live = self.heap, self.live
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                v.append(bid)
        return v

    def order(self, waiting, running, now):
        return list(range(len(waiting)))
