"""Joint policy.

Eviction ranks idle blocks by a key fixed when they turn idle: generated-token
blocks first (never reused), then cold prompt blocks, then protected prompt
blocks (session sent >=2 requests); LRU inside each class.

Admission orders waiting requests by predicted output length: the session's
previous output (turn 1: 12 blocks), shortest first."""
import heapq

from kvpolicy.api import Policy as Base

TURN1_OUT = 12  # predicted output blocks for a session's first request (~ mean)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}      # session -> set of requests seen
        self.out_blocks = {}     # request -> output blocks cached
        self.sess_last_out = {}  # session -> output blocks of its latest request

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        reqs = self.sess_reqs.get(block.session)
        if reqs is not None and len(reqs) > 1:
            return (2, now)  # protected: after every cold prompt block
        return (1, now)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None:
            self.sess_reqs.setdefault(block.session, set()).add(block.request)
        if block.is_output:
            c = self.out_blocks.get(block.request, 0) + 1
            self.out_blocks[block.request] = c
            self.sess_last_out[block.session] = c  # turns of a session do not overlap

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
        last = self.sess_last_out
        return sorted(range(len(waiting)),
                      key=lambda i: last.get(waiting[i].session, TURN1_OUT))
