"""Output blocks first, then LRU with a protection bonus by session turn count.

A prompt block's key is the time it turned idle plus a bonus (ms) that grows
with the number of turns its session has had: a session seen once comes back
only a third of the time, one seen twice or more about 90-99% of the time.
The cache cannot hold every active session, so a stable preference for
long-running sessions beats LRU, which evicts each session just before it
returns. Smallest key goes. Blocks of one request turn idle tail first, so a
session loses its tail before its head.

A block idle longer than DEAD_MS goes before anything in the heap: its
session has most likely ended, whatever its turn count.
"""
import heapq
from collections import OrderedDict

from kvpolicy.api import Policy as Base

SECOND_TURN_MS = 8000.0  # bonus once a session has had a second turn
TURN_BONUS_MS = 30000.0  # per further turn
TURN_CAP = 7         # further turns beyond this add nothing
DEAD_MS = 1e12
DEPTH_PEN_MS = 100.0     # per block of depth: deep tails go first


def bonus(k):
    if k <= 1:
        return 0.0
    return SECOND_TURN_MS + TURN_BONUS_MS * min(k - 2, TURN_CAP)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}             # id -> stamp of the live entry
        self.lru = OrderedDict()   # id -> time it turned idle, oldest first
        self.seq = 0
        self.turns = {}            # session -> requests seen
        self.last_req = {}         # session -> last request id

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            key = now - 1e15
        else:
            key = (now + bonus(self.turns.get(block.session, 1))
                   - DEPTH_PEN_MS * block.depth)
        self.seq += 1
        self.idle[block.id] = block.stamp
        self.lru[block.id] = now
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def _drop(self, bid):
        self.idle.pop(bid, None)
        self.lru.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims, heap, idle, lru = [], self.heap, self.idle, self.lru
        limit = now - DEAD_MS
        while lru and len(victims) < n:
            bid, since = next(iter(lru.items()))
            if since > limit:
                break
            lru.popitem(last=False)
            del idle[bid]
            victims.append(bid)
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                del lru[bid]
                victims.append(bid)
        return victims
