"""Joint policy: eviction keyed by block class then LRU; FCFS admission."""
import heapq

from kvpolicy.api import Policy as Base

TURN_BONUS = 2000.0  # ms of extra survival per earlier request of the session
TURN_CAP = 4         # bonus counts at most this many earlier requests


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> ids of requests that cached blocks

    def nreq(self, session):
        return len(self.sess_reqs.get(session, ()))

    # ---- cache ----
    def key(self, block, now):
        # 0: generated tokens, never reused. 1: prompt of a session seen once
        # and never shared (a follow-up is unlikely). 2: everything else, with
        # longer sessions kept longer. LRU within.
        if block.is_output:
            return (0, now)
        n = self.nreq(block.session)
        if block.hits == 0 and n < 2:
            return (1, now)
        return (2, now + TURN_BONUS * min(n - 1, TURN_CAP))

    def on_cached(self, block, now):
        if block.session is not None:
            s = self.sess_reqs.get(block.session)
            if s is None:
                s = self.sess_reqs[block.session] = set()
            s.add(block.request)

    def on_idle(self, block, now):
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

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
