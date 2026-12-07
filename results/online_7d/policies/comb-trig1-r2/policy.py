"""Eviction: generated-token blocks first (never reused), then prompt blocks by
idle time plus a bonus per past hit (blocks that were shared stay longer).
Admission: preempted requests first (in arrival order), then the rest by
estimated uncached prompt tokens minus a credit for time waited, smallest first."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS = 40000.0  # ms of extra life per past hit
AGE_RATE = 0.2  # tokens of priority gained per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []      # prompt blocks: (key, seq, id, stamp)
        self.live = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.idle_out = {}  # output blocks, evicted before any prompt block

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        self.seq += 1
        self.live[block.id] = block.stamp
        key = now + HIT_BONUS * block.hits
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.live.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.live.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        v = []
        for bid in self.idle_out:
            if len(v) >= n:
                break
            v.append(bid)
        heap, live = self.heap, self.live
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                v.append(bid)
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        first, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted:
                first.append(i)
            else:
                age = AGE_RATE * (now - w.first_seen)
                rest.append((w.prompt_tokens - age, i))
        rest.sort()
        return first + [i for _, i in rest]
