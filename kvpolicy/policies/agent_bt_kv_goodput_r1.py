"""Generated-token blocks first (never reused); then prompt blocks by a
GreedyDual-style key: L + value, where L is the key of the last prompt block
evicted (so priorities age at the rate the cache turns over) and value grows
with past hits and with evidence that the session will send another turn.

Keys are fixed when a block turns idle, in a heap with lazy deletion.
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

BASE = 1.0          # value of a fresh, never-hit block
HIT_W = 2.0        # extra value per past hit
MAX_HITS = 4
SESS_W = 4.0      # extra value when the session already sent >= 2 requests
SESS_W2 = 0.0      # and a bit more per further request
PREEMPT_W = 1e6    # request went idle before producing output: it will be back


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.out = {}        # idle output blocks, oldest first
        self.idle = {}       # id -> stamp of live heap entry
        self.seq = 0
        self.L = 0.0
        self.sess_reqs = {}  # session -> set of requests seen
        self.has_out = set() # requests that produced output
        self.c = Counter()

    def on_cached(self, block, now):
        if block.is_output:
            self.has_out.add(block.request)
        elif block.session is not None:
            self.sess_reqs.setdefault(block.session, set()).add(block.request)

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        v = BASE + HIT_W * min(block.hits, MAX_HITS)
        s = self.sess_reqs.get(block.session)
        if s is not None and len(s) >= 2:
            v += SESS_W + SESS_W2 * min(len(s) - 2, 3)
        if block.request not in self.has_out:
            v += PREEMPT_W
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.L + v, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        out = self.out
        while out and len(victims) < n:
            bid = next(iter(out))
            del out[bid]
            victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                if k > self.L and k - self.L < PREEMPT_W:
                    self.L = k
        return victims

    def stats(self):
        return {"L": self.L, "idle_prompt": len(self.idle), "idle_out": len(self.out)}
