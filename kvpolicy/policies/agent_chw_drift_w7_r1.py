"""LRU with a head start for likely-reused prompt blocks + FCFS admission.

Idle blocks sit in one heap keyed by the time they turned idle. Prompt blocks
that were hit, or that belong to a session already seen with 2+ requests, get
a bonus added to their key, so they are evicted later. The bonus is a fraction
of the cache turnover time (capacity * mean time per eviction).
"""
import heapq

from kvpolicy.api import Policy as Base

FRAC = 0.45


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.first_evict = None
        self.evictions = 0
        self.session_reqs = {}  # session -> set of request ids (capped at 2)

    def bonus(self, now):
        if not self.evictions:
            return 0.0
        return FRAC * self.capacity_blocks * (now - self.first_evict) / self.evictions

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            reqs = self.session_reqs.setdefault(s, set())
            if len(reqs) < 2:
                reqs.add(block.request)

    def on_idle(self, block, now):
        key = now
        if not block.is_output:
            s = block.session
            multi = s is not None and len(self.session_reqs.get(s, ())) >= 2
            if block.hits or multi:
                key += self.bonus(now)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if self.first_evict is None:
            self.first_evict = now
        self.evictions += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))

    def stats(self):
        return {"evictions": self.evictions}
