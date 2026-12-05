"""Joint policy: output-first, hit-aware LRU eviction; shortest-remaining-prefill
admission with aging so old requests are never starved."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 40000.0    # eviction: each log-hit buys this much extra idle lifetime
MULTI_BONUS_MS = 10000.0  # eviction: blocks of sessions already seen with 2+ requests
PROTECT_QUEUED = False    # eviction: defer blocks of queued sessions (tried: no gain)
SJF = True                # admission: shortest estimated prefill first
AGE_TOKENS_PER_MS = 2.0   # admission: waiting 1 ms is worth this many prompt tokens
CACHED_BOOST = 1.0        # admission: extra priority per resident (cheap, at-risk) token


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.resident = defaultdict(int)  # session -> prompt blocks in cache
        self.reordered = 0
        self.last_req = {}  # session -> last request id seen
        self.multi = set()  # sessions seen with 2+ requests
        self.waiting_sessions = set()  # sessions in the queue at the last order()

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.resident[s] += 1
            r = self.last_req.get(s)
            if r != block.request:
                if r is not None:
                    self.multi.add(s)
                self.last_req[s] = block.request

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18
        else:
            key = now + HIT_BONUS_MS * math.log1p(block.hits)
            if block.session in self.multi:
                key += MULTI_BONUS_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.resident[s] - 1
            if c > 0:
                self.resident[s] = c
            else:
                self.resident.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, deferred = self.waiting_sessions, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) == e[3]:
                if PROTECT_QUEUED and e[4] is not None and e[4] in protect:
                    deferred.append(e)  # its session is queued: keep it if we can
                    continue
                del idle[bid]
                victims.append(bid)
        for e in deferred:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2 or not SJF:
            return list(range(len(waiting)))
        bs = self.block_size
        res = self.resident
        keys = []
        for i, w in enumerate(waiting):
            cached = res.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0)
            k = work - CACHED_BOOST * cached - AGE_TOKENS_PER_MS * (now - w.first_seen)
            if w.preempted:
                k -= 1e12
            keys.append((k, i))
        keys.sort()
        out = [i for _, i in keys]
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"reordered": self.reordered, "sessions_resident": len(self.resident),
                "multi_sessions": len(self.multi), "sessions": len(self.last_req)}
