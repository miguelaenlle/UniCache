"""Joint policy (submission 20 after ablation; see EXPLAIN.md).

Eviction: strict tiers, least recently used inside each tier:
  0 generated-token blocks (never reused),
  1 prompt blocks of a session seen with one request,
  2 prompt blocks of a session seen with >=2 requests.
Admission: a request of a session with nothing cached yet gets a NEW_MS head start over FCFS."""
import heapq

from kvpolicy.api import Policy as Base

NEW_MS = 10000.0  # head start of a new session's first request over FCFS


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> set of request ids that cached prompt blocks (capped at 2)

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        if not block.is_output and len(reqs) < 2:
            reqs.add(block.request)

    def tier(self, block):
        if block.is_output:
            return 0
        reqs = self.sess_reqs.get(block.session)
        return 2 if reqs is not None and len(reqs) > 1 else 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.tier(block), now, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def order(self, waiting, running, now):
        seen = self.sess_reqs
        keys = []
        for i, w in enumerate(waiting):
            new = w.session is None or w.session not in seen
            keys.append((w.first_seen - (NEW_MS if new else 0), i))
        keys.sort()
        return [i for _, i in keys]
