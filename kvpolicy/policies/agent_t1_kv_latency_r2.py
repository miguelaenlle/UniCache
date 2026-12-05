"""Output blocks first; then prompt blocks by idle time, with sessions that
have already come back (more turns seen) treated as more recent.

Measured on this traffic: generated blocks are never reused; a session that
has had 3+ turns comes back ~97% of the time, with a return rate that is flat
for ~16 s of idleness and then decays; after one turn only ~45% come back,
and slowly. So idle order is right within a class, and first-turn prompts
are worth less than the same-age blocks of an established session.
"""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MS = (0.0, 20000.0, 40000.0)  # credit by turns seen: 1, 2, 3+


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks, insertion-ordered
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.sess_last = {}  # session -> last request seen
        self.sess_req = {}  # session -> requests seen

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_req[s] = self.sess_req.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        self.idle[block.id] = block.stamp
        turns = self.sess_req.get(block.session, 3) if block.session is not None else 3
        key = now + BONUS_MS[min(turns, 3) - 1]
        # equal keys: tail before head, so a prefix is never holed
        heapq.heappush(self.heap, (key, -block.depth, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            if len(out) >= n:
                break
            out.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                out.append(bid)
        return out
