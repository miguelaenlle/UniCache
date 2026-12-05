"""Output blocks first; prompt blocks ranked by recency plus a bonus for
sessions that have shown they come back (more turns), minus a penalty for
depth (tails of very long contexts go first) and for sessions whose turns are
far apart."""
import heapq
import math

from kvpolicy.api import Policy as Base

TURN_BONUS_MS = 400000.0  # per log2(turns)
TURN_CAP = 8
DEPTH_MS = 100.0
TAIL_MS = 5000.0         # bonus per block of distance from the session's tail
TAIL_CAP = 32    # penalty per block of depth
GAP_W = 0.0              # penalty per ms of the session's typical turn gap
GAP_ALPHA = 0.3           # EWMA weight of the newest gap
DEAD_KILL = True          # evict blocks a session's new turn diverged from


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.turns = {}      # session -> number of requests seen
        self.last_req = {}   # session -> last request id seen
        self.last_idle = {}  # session -> when its blocks last turned idle
        self.gap = {}        # session -> EWMA of idle-to-next-request gap
        self.ngap = 0
        self.sumgap = 0.0
        self.sess_blocks = {}  # session -> {id: block} of cached blocks
        self.ndead = 0
        self.tail = {}         # session -> deepest prompt block of its latest request

    def on_cached(self, block, now):
        sess = block.session
        if sess is None:
            return
        blocks = self.sess_blocks.get(sess)
        if blocks is None:
            blocks = self.sess_blocks[sess] = {}
        if self.last_req.get(sess) == block.request:
            blocks[block.id] = block
            if not block.is_output and block.depth > self.tail.get(sess, -1):
                self.tail[sess] = block.depth
            return
        if not block.is_output:
            self.tail[sess] = block.depth
        # A new request of this session starts computing at block.depth: the
        # session's older idle blocks at that depth or deeper are off its path.
        if DEAD_KILL:
            d = block.depth
            idle = self.idle
            for b in blocks.values():
                if b.depth >= d and b.id in idle and not b.is_output:
                    self.seq += 1
                    idle[b.id] = b.stamp
                    heapq.heappush(self.heap, (-2e18 + now, self.seq, b.id, b.stamp))
                    self.ndead += 1
        blocks[block.id] = block
        self.last_req[sess] = block.request
        self.turns[sess] = self.turns.get(sess, 0) + 1
        li = self.last_idle.get(sess)
        if li is not None:
            g = now - li
            old = self.gap.get(sess)
            self.gap[sess] = g if old is None else old + GAP_ALPHA * (g - old)
            self.ngap += 1
            self.sumgap += g

    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        sess = block.session
        t = self.turns.get(sess, 1)
        k = now + TURN_BONUS_MS * math.log2(min(t, TURN_CAP)) - DEPTH_MS * block.depth
        if TAIL_MS:
            r = self.tail.get(sess, block.depth) - block.depth
            k += TAIL_MS * min(max(r, 0), TAIL_CAP)
        if GAP_W:
            g = self.gap.get(sess)
            if g is None:
                g = self.sumgap / self.ngap if self.ngap else 0.0
            k -= GAP_W * g
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.session is not None:
            self.last_idle[block.session] = now
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        blocks = self.sess_blocks.get(block.session)
        if blocks is not None:
            blocks.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"dead_marked": self.ndead, "mean_gap_ms": round(self.sumgap / self.ngap) if self.ngap else 0}
