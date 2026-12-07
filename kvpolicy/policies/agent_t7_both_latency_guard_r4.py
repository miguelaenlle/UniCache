"""Joint policy.

Eviction: generated-token blocks first (never reused). Then idle prompt blocks
in least-recently-used order, where a block's idle time is counted from when it
turned idle plus a bonus that grows with how many turns its session has had
(long sessions are likely to continue). Blocks of sessions with a request in
the waiting queue are kept until nothing else is left.

Admission: cheapest-first by estimated uncached prompt tokens, with aging so
no request waits too long.
"""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # idle output blocks, oldest first
        self.heap = []         # (key, seq, id, stamp, session)
        self.idle = {}         # id -> stamp of live heap entry
        self.seq = 0
        self.sess_blocks = {}  # session -> prompt blocks in cache
        self.block_sess = {}   # id -> session for cached prompt blocks
        self.last_req = {}
        self.turns = {}        # session -> turns seen
        self.protected = set()
        self.bonus = params.get("bonus", 1000.0)    # ms per turn
        self.bonus_cap = params.get("bonus_cap", 20000.0)
        self.aging = params.get("aging", 0.5)  # tokens per ms waited
        self.n_order = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1
        if not block.is_output:
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1
            self.block_sess[block.id] = s

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        s = block.session
        b = 0.0
        if s is not None:
            b = min(self.bonus * self.turns.get(s, 0), self.bonus_cap)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (now + b, self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        s = self.block_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims = list(islice(self.out_idle, n))
        if len(victims) >= n:
            return victims
        heap, idle, prot = self.heap, self.idle, self.protected
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if e[4] is not None and e[4] in prot:
                held.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        for e in held:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        bs = self.block_size
        sb = self.sess_blocks
        a = self.aging
        self.protected = {w.session for w in waiting if w.session is not None}
        keys = []
        for i, w in enumerate(waiting):
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0)
            keys.append((work - a * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        t = sorted(self.turns.values())
        return {"order_calls": self.n_order,
                "turns_q": [t[int(len(t) * f)] for f in (0.1, 0.5, 0.9)] if t else None}
