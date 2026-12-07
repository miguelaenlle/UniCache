"""Tiered eviction.

0. Dead blocks: the session's next request did not reuse them (its prompt
   diverged before them).
1. Output blocks: the next prompt never contains generated text.
2. Prompt blocks: LRU with two adjustments. Short sessions, which meet the
   latency target even on a full miss, are treated as older than they are
   (a bonus of up to W ms for sessions of LCAP blocks or more, tapering above
   LHIGH). Sessions that usually take long between turns are treated as
   older too.
Within a tier, blocks of one request leave tail first, so a returning
session still hits its prefix.
"""
import heapq
import math
from collections import deque

from kvpolicy.api import Policy as Base

W = 10000.0      # ms of extra life for a session at or above LCAP blocks
LCAP = 128       # blocks (2k tokens)
LHIGH = 384      # blocks (6k tokens): bonus tapers above this
K_GAP = 0.8     # ms of age added per ms of the session's typical gap
GAP0 = 10000.0   # typical gap assumed before a session has shown one


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}       # id -> stamp of the idle block
        self.seq = 0
        self.out = deque()   # (id, stamp) of idle output blocks
        self.dead = deque()  # (id, stamp)
        self.rank = []       # heap: (key, seq, id, stamp), smallest evicted first
        self.sess_len = {}   # session -> deepest prompt block seen
        self.last_req = {}   # session -> latest request id
        self.last_end = {}   # session -> time its blocks last turned idle
        self.loggap = {}     # session -> EMA of log(gap ms)
        self.sess_idle = {}  # session -> {id: depth} of its idle prompt blocks
        self.n_dead = 0

    def on_cached(self, block, now):
        s = block.session
        if block.request != self.last_req.get(s):
            # First block computed by a new request of this session.
            self.last_req[s] = block.request
            end = self.last_end.get(s)
            if end is not None:
                lg = math.log(max(now - end, 100.0))
                old = self.loggap.get(s)
                self.loggap[s] = lg if old is None else 0.6 * old + 0.4 * lg
            if not block.is_output:
                # Its prefix match stopped at this depth: the session's idle
                # blocks at or past it will not be reused.
                d0 = block.depth
                blocks = self.sess_idle.get(s)
                if blocks:
                    idle = self.idle
                    for bid, d in blocks.items():
                        if d >= d0:
                            self.dead.append((bid, idle[bid]))
                            self.n_dead += 1
        if not block.is_output and block.depth > self.sess_len.get(s, -1):
            self.sess_len[s] = block.depth

    def on_idle(self, block, now):
        s = block.session
        self.last_end[s] = now
        bid, stamp = block.id, block.stamp
        self.idle[bid] = stamp
        if block.is_output:
            self.out.append((bid, stamp))
            return
        blocks = self.sess_idle.get(s)
        if blocks is None:
            blocks = self.sess_idle[s] = {}
        blocks[bid] = block.depth
        L = self.sess_len.get(s, block.depth)
        lg = self.loggap.get(s)
        gap = GAP0 if lg is None else math.exp(lg)
        bonus = W * min(L, LCAP) / LCAP * min(1.0, LHIGH / max(L, 1))
        self.seq += 1
        heapq.heappush(self.rank, (now + bonus - K_GAP * gap, self.seq, bid, stamp))

    def _drop(self, block):
        self.idle.pop(block.id, None)
        blocks = self.sess_idle.get(block.session)
        if blocks:
            blocks.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)

    def _take(self, q, victims, n):
        idle = self.idle
        while q and len(victims) < n:
            bid, stamp = q.popleft()
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)

    def select_victims(self, n, now):
        victims, idle = [], self.idle
        self._take(self.dead, victims, n)
        self._take(self.out, victims, n)
        rank = self.rank
        while rank and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(rank)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"dead_marked": self.n_dead}
