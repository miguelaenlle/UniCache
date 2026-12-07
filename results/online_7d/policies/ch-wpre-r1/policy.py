"""LRU eviction, FCFS admission (vLLM's behaviour), with one change: among blocks that turned
idle at the same engine time, blocks computed by the later request go first. Within one
request, order is unchanged (tail before head)."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.req_seq = {}

    # ---- cache ----
    def on_cached(self, block, now):
        if block.request not in self.req_seq:
            self.req_seq[block.request] = len(self.req_seq)

    def on_idle(self, block, now):
        self.seq += 1
        r = self.req_seq.get(block.request, 0)
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (now, -r, self.seq, block.id, block.stamp))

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

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
