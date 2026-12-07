"""Joint policy: output blocks first, then prompt blocks by idle time plus a bonus
for blocks likely to be reused (session came back fast, block already hit).
Admission: fewest estimated uncached prompt tokens first, with aging."""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base

SESSION_BONUS = 10000.0  # ms: a session whose last turn came back fast is likely to again
HIT_BONUS = 20000.0      # ms: a block reused before (shared prefix) is likely reused again
FAST_GAP = 60000.0       # ms: a session whose last turn came back sooner than this keeps the bonus
AGING = 0.25             # queue: prompt tokens of priority gained per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks: never reused, evict first
        self.heap = []      # prompt blocks: (key, seq, id, stamp)
        self.idle = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.last_req = {}  # session -> last request seen
        self.resident = {}  # session -> its prompt blocks still in cache
        self.last_gap = {}  # session -> ms from its previous request's end to its latest one
        self.sess_end = {}  # session -> last time one of its prompt blocks turned idle

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if not block.is_output:
            self.resident[s] = self.resident.get(s, 0) + 1
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            if s in self.sess_end:
                self.last_gap[s] = now - self.sess_end[s]

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        self.sess_end[block.session] = now
        key = now
        if self.last_gap.get(block.session, FAST_GAP) < FAST_GAP:
            key += SESSION_BONUS
        if block.hits > 0:
            key += HIT_BONUS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output:
            s = block.session
            r = self.resident.get(s, 0) - 1
            if r > 0:
                self.resident[s] = r
            else:
                self.resident.pop(s, None)
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        """Fewest estimated uncached prompt tokens first, with aging."""
        if len(waiting) < 2:
            return list(range(len(waiting)))
        res, bs = self.resident, self.block_size
        def score(i):
            w = waiting[i]
            todo = w.prompt_tokens
            todo -= min(todo, res.get(w.session, 0) * bs)
            waited = now - w.first_seen
            return todo - AGING * waited
        return sorted(range(len(waiting)), key=score)
