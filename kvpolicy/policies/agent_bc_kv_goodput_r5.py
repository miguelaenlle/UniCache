"""Evict by expected reuse, with per-class decay.

Output blocks go first (never reused). Each idle prompt block falls in a class
(session turns, session prompt length, times already reused) when it turns
idle. A block's value is p_c * exp(-(now - idle_since) / tau_c). Within a class
that order is plain LRU, so each class is an insertion-ordered dict; to evict
we score the head of each class at `now` and take the lowest, repeatedly.
Within a request blocks turn idle tail first, so tails leave first.

Measured on this traffic (stats below): sessions return after minutes, idle
blocks survive ~10 s, so P(return soon) is what counts. It rises with turns
seen and with prompt length; blocks already reused are reused again, later.
"""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

TAU_MS = 15000.0     # decay for blocks never reused
TAU_HIT_MS = 40000.0
TAU_SHORT_MS = 3000.0  # never reused, session prompt under 4k tokens  # decay for blocks already reused
# P(another turn soon | k turns seen so far)
P_RETURN = {1: 0.03, 2: 0.075, 3: 0.15, 4: 0.18}
P_MORE = 0.2
LEN_W = (0.3, 0.6, 0.7, 0.85, 1.2)  # by prompt length of the session's last request
HIT_P = 3.0# per past reuse, up to MAX_HITS
MAX_HITS = 8


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}      # idle output blocks, oldest first
        self.queues = {}   # class -> {block id: idle_since}, oldest first
        self.cparams = {}  # class -> (log p, 1 / tau)
        self.where = {}    # idle block id -> class
        self.sess = {}     # session -> [last request, turns, prompt blocks of last request]
        self.s = defaultdict(int)

    def on_cached(self, block, now):
        sid = block.session
        if sid is None:
            return
        st = self.sess.get(sid)
        if st is None:
            st = self.sess[sid] = [block.request, 1, 0]
        elif st[0] != block.request:
            st[0] = block.request
            st[1] += 1
            st[2] = 0
        if not block.is_output and block.depth >= st[2]:
            st[2] = block.depth + 1

    def classify(self, block):
        st = self.sess.get(block.session)
        if st is None:
            turns, d = 1, 0
        else:
            turns, d = min(st[1], 5), st[2]
        b = 0 if d < 32 else 1 if d < 128 else 2 if d < 256 else 3 if d < 512 else 4
        h = min(block.hits, MAX_HITS)
        c = (turns, b, h)
        if c not in self.cparams:
            p = P_RETURN.get(turns, P_MORE) * LEN_W[b]
            if h:
                p = max(p, HIT_P * h)
            tau = TAU_HIT_MS if h else TAU_MS if b >= 3 else TAU_SHORT_MS
            self.cparams[c] = (math.log(p), 1.0 / tau)
            self.queues[c] = {}
        return c

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        c = self.classify(block)
        self.where[block.id] = c
        self.queues[c][block.id] = block.idle_since

    def drop(self, bid):
        c = self.where.pop(bid, None)
        if c is not None:
            del self.queues[c][bid]
        else:
            self.out.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self.drop(block.id)

    def on_evicted(self, block, now):
        self.drop(block.id)
        self.s["evicted_hit0" if block.hits == 0 else "evicted_hit+"] += 1

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heads = []
        iters = {}
        for c, q in self.queues.items():
            if q:
                it = iter(q.items())
                bid, t = next(it)
                lp, inv = self.cparams[c]
                heads.append((lp - (now - t) * inv, bid, c))
                iters[c] = it
        heapq.heapify(heads)
        while heads and len(victims) < n:
            _, bid, c = heads[0]
            victims.append(bid)
            nxt = next(iters[c], None)
            if nxt is None:
                heapq.heappop(heads)
            else:
                lp, inv = self.cparams[c]
                heapq.heapreplace(heads, (lp - (now - nxt[1]) * inv, nxt[0], c))
        return victims

    def stats(self):
        d = dict(self.s)
        d["classes"] = len(self.queues)
        return d
