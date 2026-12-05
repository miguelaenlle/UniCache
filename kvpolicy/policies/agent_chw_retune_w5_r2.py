"""Joint policy: eviction drops generated-token blocks first, then idle prompt
blocks by recency adjusted for reuse and depth; admission is shortest prompt
first with aging so no request waits too long."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 5000.0   # each past reuse makes a block look this much more recent
DEPTH_MS = 0.0         # shallower blocks (shared prefixes) look more recent
AGE_TOKENS_PER_MS = 4.0
SESSION_MS = 30000.0     # blocks of sessions already past their first turn  # aging: waiting 1 ms offsets this many prompt tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess = {}  # session -> number of leading prompt blocks believed cached
        self.last_req = {}  # session -> last request seen computing blocks
        self.turns = {}  # session -> requests seen computing blocks

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1
        if s is not None and not block.is_output and block.depth + 1 > self.sess.get(s, 0):
            self.sess[s] = block.depth + 1

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_BONUS_MS * min(block.hits, 20) - DEPTH_MS * block.depth
        if self.turns.get(block.session, 0) > 1:
            k += SESSION_MS
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output and self.sess.get(s, 0) > block.depth:
            self.sess[s] = block.depth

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
        def prio(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            rem = w.prompt_tokens - w.computed_tokens
            if w.session is not None:
                rem -= self.block_size * self.sess.get(w.session, 0)
            return rem - AGE_TOKENS_PER_MS * (now - w.first_seen)
        return sorted(range(len(waiting)), key=prio)
