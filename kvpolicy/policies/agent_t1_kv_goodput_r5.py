"""Output blocks first; prompt blocks ranked by when their session is expected
to return.

Each session's think time (end of one request to the start of the next) is
tracked as an EWMA g. A prompt block turning idle gets the key
    now - ALPHA * g + BETA * log2(prompt blocks + 1)
and the smallest key is evicted first. Sessions that come back quickly keep
their blocks; sessions still on their first turn (most never return) use a
large default g, so they go early. Short prompts are kept slightly longer.
Blocks of one request share a key, so its tail goes before its head."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

ALPHA = 2.0            # weight of the session's expected gap in the key
DEFAULT_GAP = 200000.0  # ms, for sessions on their first turn
BETA = -5000.0           # ms per doubling of the request's prompt length
FIRST_GAP = 200000.0    # ms, effective g of a first turn that will be followed up
EWMA = 0.5


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp of the live heap entry
        self.seq = 0
        self.req_seen = set()
        self.req_len = {}     # request -> prompt length in blocks (deepest cached)
        self.last_idle = {}   # session -> last time one of its prompt blocks turned idle
        self.gap = {}         # session -> EWMA think time, ms
        self.st = defaultdict(int)
        self.sess_n = defaultdict(int)
        self.first_req = {}   # session -> its first request, until a second arrives
        self.first_counted = set()
        self.first_n = defaultdict(int)   # log2 length -> first turns seen
        self.cont_n = defaultdict(int)    # log2 length -> first turns followed up
        self.typ_gap = 15000.0            # EWMA of first-to-second-turn gaps
        self.first_gaps = []
        self.later_gaps = []

    def key(self, block, now):
        if block.is_output:
            return -1e18
        size = self.req_len.get(block.request, 1)
        g = self.gap.get(block.session)
        if g is None:
            # first turn: how often do first prompts of this length get a follow-up?
            b = int(math.log2(size))
            if block.session is not None and block.session not in self.first_counted:
                self.first_counted.add(block.session)
                self.first_n[b] += 1
            p = (self.cont_n[b] + 1.0) / (self.first_n[b] + 2.0)
            g = p * FIRST_GAP + (1 - p) * DEFAULT_GAP
        return now - ALPHA * g + BETA * math.log2(size + 1)

    def on_cached(self, block, now):
        if not block.is_output and block.depth >= self.req_len.get(block.request, 0):
            self.req_len[block.request] = block.depth + 1
        if block.request in self.req_seen:
            return
        self.req_seen.add(block.request)
        s = block.session
        if s is not None:
            self.sess_n[s] += 1
            if self.sess_n[s] == 1:
                self.first_req[s] = block.request
            elif self.sess_n[s] == 2:
                r = self.first_req.pop(s)
                self.cont_n[int(math.log2(self.req_len.get(r, 1)))] += 1
        if s is None or s not in self.last_idle:
            return
        g = max(0.0, now - self.last_idle[s])
        old = self.gap.get(s)
        if old is None:
            self.typ_gap = 0.9 * self.typ_gap + 0.1 * g
            self.first_gaps.append(g)
        else:
            self.later_gaps.append(g)
        self.gap[s] = g if old is None else EWMA * g + (1 - EWMA) * old

    def on_idle(self, block, now):
        if not block.is_output and block.session is not None:
            self.last_idle[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"first_n": dict(sorted(self.first_n.items())),
                "cont_n": dict(sorted(self.cont_n.items())),
                "typ_gap": round(self.typ_gap),
                "first_gaps": self.quant(self.first_gaps),
                "later_gaps": self.quant(self.later_gaps)}

    @staticmethod
    def quant(v):
        v = sorted(v)
        if not v:
            return []
        return [len(v)] + [round(v[int(q * (len(v) - 1))]) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]
