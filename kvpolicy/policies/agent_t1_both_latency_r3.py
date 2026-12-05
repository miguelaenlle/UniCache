"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks in
least-recently-idle order, where a block of a session that has had many turns
counts as idle later than it did (long sessions tend to continue). Prompt
blocks of sessions with a request waiting are spared.

Admission: shortest estimated uncached prompt first, with aging."""
import heapq
import math
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # output blocks, oldest idle first
        self.heap = []      # (key, seq, block id, stamp, session) of idle prompt blocks
        self.live = {}      # block id -> stamp of its live heap entry
        self.seq = 0
        self.sess = {}      # session -> set of cached prompt depths
        self.contig = {}    # session -> cached contiguous prefix blocks (memo)
        self.first = {}     # session -> lowest depth it computed itself
        self.turns = {}     # session -> requests seen so far
        self.seen = set()
        self.waiting_sess = set()  # sessions with a request in the queue
        self.aging = params.get("aging", 0.2)   # tokens per ms waited
        self.beta = params.get("beta", 14000.0)  # ms of recency per doubling of turns
        # most sessions are single-turn: a session that came back once is far
        # likelier to come back again
        self.step = params.get("step", 0.0)
        self.delta = params.get("delta", 5000.0)  # ms per doubling of session prompt blocks
        self.maxd = {}  # session -> deepest prompt block it computed
        self.gamma = params.get("gamma", 0.0)   # ms of recency lost per ms of think time
        self.think0 = params.get("think0", 8000.0)
        self.think = {}     # session -> smoothed time from its last block idle to next arrival
        self.last_end = {}  # session -> when its prompt blocks last turned idle

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output or block.session is None:
            return
        self.sess.setdefault(block.session, set()).add(block.depth)
        f = self.first.get(block.session)
        if f is None or block.depth < f:
            self.first[block.session] = block.depth
        if block.depth > self.maxd.get(block.session, -1):
            self.maxd[block.session] = block.depth
        self.contig.pop(block.session, None)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = block.session
        self.last_end[s] = now
        t = self.turns.get(s, 0)
        key = (now + self.beta * math.log2(1 + t)
               + (self.step if t >= 2 else 0.0)
               + self.delta * math.log2(1 + self.maxd.get(s, 0))
               - self.gamma * self.think.get(s, self.think0))
        self.seq += 1
        self.live[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.live.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.live.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = self.sess.get(block.session)
            if s is not None:
                s.discard(block.depth)
                if not s:
                    del self.sess[block.session]
                self.contig.pop(block.session, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        heap, live, prot = self.heap, self.live, self.waiting_sess
        held = []
        while heap and len(v) < n:
            e = heapq.heappop(heap)
            if live.get(e[2]) != e[3]:
                continue  # stale
            if e[4] is not None and e[4] in prot:
                held.append(e)
                continue
            del live[e[2]]
            v.append(e[2])
        for e in held:
            if len(v) < n:
                del live[e[2]]
                v.append(e[2])
            else:
                heapq.heappush(heap, e)
        return v

    # ---- queue ----
    def cached_tokens(self, session):
        if session is None:
            return 0
        c = self.contig.get(session)
        if c is None:
            s = self.sess.get(session)
            c = 0
            if s:
                # blocks below the session's own first block are a shared
                # prefix computed by another session: assume still cached
                c = self.first.get(session, 0)
                while c in s:
                    c += 1
            self.contig[session] = c
        return c * self.block_size

    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting}
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                s = w.session
                self.turns[s] = self.turns.get(s, 0) + 1
                last = self.last_end.get(s)
                if last is not None:
                    x = max(now - last, 0.0)
                    g = self.think.get(s)
                    self.think[s] = x if g is None else 0.5 * (g + x)
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-1e18, i))
                continue
            work = max(w.prompt_tokens - self.cached_tokens(w.session), 16)
            keys.append((work - self.aging * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        reach = [0] * 9   # sessions reaching turn >= 2**b
        for t in self.turns.values():
            for b in range(9):
                if t >= 1 << b:
                    reach[b] += 1
        return {"sessions": len(self.turns), "heap": len(self.heap),
                "reach_pow2": reach}
