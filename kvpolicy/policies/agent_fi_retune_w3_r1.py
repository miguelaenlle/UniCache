"""Joint policy: least recently used eviction that spares the cached prefix of
sessions with a request waiting in the queue; first come first served admission.

A waiting request is about to reuse its session's blocks, which are often the
oldest idle ones (turns come back ~1.4 s apart). Plain LRU can evict them to
make room for the requests admitted ahead of it in the same pass."""
import heapq
from collections import deque

from kvpolicy.api import Policy as Base

WAIT_FRESH_MS = 50.0  # trust the waiting set from order() this long
STALE_FIRST = True    # a session's idle blocks its newest request skipped go first


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.waiting_sessions = set()
        self.waiting_at = -1e18
        self.deferred = 0
        self.sess_idle = {}   # session -> {id: stamp} of its idle blocks
        self.sess_req = {}    # session -> newest request that computed a block
        self.stale = deque()  # (id, stamp) skipped by the session's newest request
        self.stale_evicted = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if not STALE_FIRST or s is None or self.sess_req.get(s) == block.request:
            return
        self.sess_req[s] = block.request
        d = self.sess_idle.get(s)
        if d:
            self.stale.extend(d.items())

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = block.session
        heapq.heappush(self.heap, (now, self.seq, block.id, block.stamp, s))
        if s is not None:
            self.sess_idle.setdefault(s, {})[block.id] = block.stamp

    def _gone(self, block):
        self.idle.pop(block.id, None)
        d = self.sess_idle.get(block.session)
        if d is not None:
            d.pop(block.id, None)
            if not d:
                del self.sess_idle[block.session]

    def on_hit(self, block, now, was_idle):
        self._gone(block)

    def on_evicted(self, block, now):
        self._gone(block)

    def select_victims(self, n, now):
        victims, heap, idle, stale = [], self.heap, self.idle, self.stale
        while stale and len(victims) < n:
            bid, stamp = stale.popleft()
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
                self.stale_evicted += 1
        ws = self.waiting_sessions if now - self.waiting_at <= WAIT_FRESH_MS else ()
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            if idle.get(e[2]) != e[3]:
                continue
            if e[4] in ws:
                deferred.append(e)
                continue
            del idle[e[2]]
            victims.append(e[2])
        # only if nothing else is left: protected blocks, oldest first
        for e in deferred:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        self.deferred += len(deferred)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        self.waiting_at = now
        return list(range(len(waiting)))

    def stats(self):
        return {"deferred": self.deferred, "stale_evicted": self.stale_evicted}
