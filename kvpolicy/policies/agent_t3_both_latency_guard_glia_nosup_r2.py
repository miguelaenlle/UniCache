"""Eviction: generated-token blocks first (never reused), then prompt blocks
least recently idle. Admission: turn-1 requests before follow-up turns, but a
request that has waited longer than MAX_WAIT goes first, in arrival order."""
import heapq

from kvpolicy.api import Policy as Base

MAX_WAIT = 14000.0  # ms; past this a request goes first, in arrival order


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sessions = set()  # sessions seen
        self.follow = {}  # request -> True if its session was seen before

    # ---- cache ----
    def on_idle(self, block, now):
        key = float("-inf") if block.is_output else now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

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
        old, first, follow = [], [], []
        for i, w in enumerate(waiting):
            if w.request not in self.follow:
                self.follow[w.request] = w.session in self.sessions
                if w.session is not None:
                    self.sessions.add(w.session)
            if now - w.first_seen > MAX_WAIT:
                old.append(i)
            elif self.follow[w.request]:
                follow.append(i)
            else:
                first.append(i)
        return old + first + follow
