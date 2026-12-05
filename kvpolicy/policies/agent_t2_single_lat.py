"""Session-aware eviction.

Measured on this traffic: only ~14% of sessions ever send a second turn, and
those that do keep going (P(next turn) rises to ~0.9+ after a few turns, with
shorter gaps). Blocks fall into four pools, evicted in this order:
  out   generated-token blocks (never reused)
  dead  prompt blocks of a session's earlier turn that its next turn did not
        reuse (the prompts diverge there; measured: never hit again)
  cold  prompt blocks of a single-turn session that nobody else has hit
  warm  everything else; multi-turn sessions get a recency bonus growing
        with turns
Within a pool the oldest goes first, so a prompt's tail leaves before its head.
"""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}         # idle output blocks, oldest first
        self.dead = {}        # idle prompt blocks a later turn skipped, oldest first
        self.cold = []        # heap of (time, seq, id, stamp)
        self.warm = []        # heap of (time + bonus, seq, id, stamp)
        self.idle = {}        # id -> stamp of the live cold/warm heap entry
        self.seq = 0
        self.sess_req = {}    # session -> last request id that computed a block
        self.sess_turns = {}  # session -> number of requests seen
        self.sess_idle = {}   # session -> ids of its idle prompt blocks in cold/warm
        self.bonus = 120000.0
        self.full_at = 3  # turns at which the bonus is fully earned
        self.due = []         # heap of (overdue deadline, seq, id, stamp)
        self.sess_end = {}    # session -> last time one of its prompt blocks went idle
        self.sess_gap = {}    # session -> EWMA of its gaps between turns, ms
        self.slack = 4.0
        self.floor = float("inf")  # overdue detection off: it raised hits, not latency

    def on_cached(self, block, now):
        s = block.session
        if self.sess_req.get(s) != block.request:
            # A new turn: it has already taken every block it reuses, so the
            # session's blocks that are still idle will not be reused.
            self.sess_req[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1
            end = self.sess_end.get(s)
            if end is not None:
                g = max(now - end, 0.0)
                old = self.sess_gap.get(s)
                self.sess_gap[s] = g if old is None else 0.5 * (old + g)
            left = self.sess_idle.pop(s, None)
            if left:
                idle, dead = self.idle, self.dead
                for bid in left:
                    if idle.pop(bid, None) is not None:
                        dead[bid] = None

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        s = block.session
        self.sess_end[s] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        self.sess_idle.setdefault(s, {})[block.id] = None
        t = self.sess_turns.get(s, 1)
        if t <= 1:
            if block.hits == 0:
                heapq.heappush(self.cold, (now, self.seq, block.id, block.stamp))
                return
            k = now
        else:
            k = now + self.bonus * min(t - 1, self.full_at) / self.full_at
            g = self.sess_gap.get(s)
            if g is not None:
                d = now + max(self.slack * g, self.floor)
                heapq.heappush(self.due, (d, self.seq, block.id, block.stamp))
        heapq.heappush(self.warm, (k, self.seq, block.id, block.stamp))

    def _forget(self, block):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)
        self.dead.pop(block.id, None)
        b = self.sess_idle.get(block.session)
        if b:
            b.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._forget(block)

    def on_evicted(self, block, now):
        self._forget(block)

    def _take(self, heap, victims, n, until=float("inf")):
        idle = self.idle
        while heap and len(victims) < n and heap[0][0] < until:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)

    def select_victims(self, n, now):
        victims = list(islice(self.out, n))
        if len(victims) < n:
            victims.extend(islice(self.dead, n - len(victims)))
        if len(victims) < n:
            self._take(self.due, victims, n, now)
        if len(victims) < n:
            self._take(self.cold, victims, n)
        if len(victims) < n:
            self._take(self.warm, victims, n)
        return victims
