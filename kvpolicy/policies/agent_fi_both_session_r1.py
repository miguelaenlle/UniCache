"""Session-aware joint policy.

Eviction, in order:
  0. generated-token blocks (never reused);
  1. prompt blocks of sessions seen with a single request, LRU;
  2. prompt blocks of multi-request sessions, by session: first sessions that
     are long overdue (probably finished) or busy (stale leftovers), then the
     session whose next turn is predicted farthest away (end of its last
     request + its observed think gap). Tail before head within a session.
Admission: follow-up turns of known sessions first, fewest uncached prompt
tokens first; then new requests in arrival order.
"""
import heapq

from kvpolicy.api import Policy as Base

DEFAULT_GAP = 15000.0  # ms, until a session shows its own
PREFILL_DIV = 64.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []  # classes 0 and 1
        self.idle = {}  # id -> stamp of live heap entry
        self.sess_idle = {}  # session -> {block id: None}, tail first
        self.where = {}  # block id -> session, for class-2 blocks
        self.sess_reqs = {}  # session -> set of request ids seen
        self.sess_cached = {}  # session -> prompt blocks it computed still in cache
        self.sess_end = {}  # session -> time its last request ended (absent: running)
        self.sess_gap = {}  # session -> last observed end-to-return gap
        self.queued = set()
        self.n_overdue = 0
        self.n_future = 0

    def _activate(self, session, now):
        le = self.sess_end.pop(session, None)
        if le is not None:
            self.sess_gap[session] = now - le

    # ---- cache ----
    def on_cached(self, block, now):
        session, request = block.session, block.request
        if session is None:
            return
        s = self.sess_reqs.get(session)
        if s is None:
            s = self.sess_reqs[session] = set()
        if request not in s:
            s.add(request)
            self._activate(session, now)
        if not block.is_output:
            self.sess_cached[session] = self.sess_cached.get(session, 0) + 1

    def on_idle(self, block, now):
        session = block.session
        if not block.is_output and session is not None:
            self.sess_end[session] = now
            s = self.sess_reqs.get(session)
            if GROUP and not SINGLE_FIRST or (s is not None and len(s) > 1) or block.hits > 0:
                d = self.sess_idle.get(session)
                if d is None:
                    d = self.sess_idle[session] = {}
                d[block.id] = None
                self.where[block.id] = session
                return
        cls = 0 if block.is_output else 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (cls, now, -block.depth, block.id, block.stamp))

    def _drop(self, bid):
        if self.idle.pop(bid, None) is None:
            session = self.where.pop(bid, None)
            if session is not None:
                d = self.sess_idle[session]
                d.pop(bid, None)
                if not d:
                    del self.sess_idle[session]

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_cached[block.session] -= 1
        self._drop(block.id)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        if len(victims) >= n or not self.sess_idle:
            return victims
        ranked = []
        for session in self.sess_idle:
            le = self.sess_end.get(session)
            if le is None:
                ranked.append((-1e18, session))  # busy: leftovers are stale
                continue
            if session in self.queued:
                ranked.append((1e18, session))
                continue
            if MODE == 0:
                s = self.sess_reqs.get(session)
                ranked.append((le + (MULTI_BONUS if s is not None and len(s) > 1 else 0), session))
                continue
            gap = self.sess_gap.get(session, DEFAULT_GAP)
            due = le + gap
            overdue = now - due
            if overdue > max(gap, DEFAULT_GAP) * OVERDUE_MULT:
                ranked.append((-1e15 - overdue, session))
                self.n_overdue += 1
            else:
                ranked.append((-due, session))
                self.n_future += 1
        ranked.sort()
        for _, session in ranked:
            for bid in list(self.sess_idle[session]):
                victims.append(bid)
                if len(victims) >= n:
                    break
            if len(victims) >= n:
                break
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        known, new = [], []
        bs = self.block_size
        for i, w in enumerate(waiting):
            s = self.sess_reqs.get(w.session) if w.session is not None else None
            if s is not None and (len(s) > 1 or w.request not in s):
                fresh = max(0, w.prompt_tokens - self.sess_cached.get(w.session, 0) * bs)
                known.append((fresh, i))
            else:
                known.append((NEW_PENALTY + (0 if w.prompt_tokens >= SHORT else 1e8) + i, i))
        known.sort()
        self.queued = {w.session for w in waiting}
        return [i for _, i in known]

    def stats(self):
        multi = sum(1 for s in self.sess_reqs.values() if len(s) > 1)
        g = sorted(self.sess_gap.values())
        gq = [round(g[int(len(g) * f)]) for f in (0, 0.1, 0.5, 0.9)] if g else []
        return {"sessions": len(self.sess_reqs), "multi": multi, "gaps": gq,
                "overdue": self.n_overdue, "future": self.n_future}


OVERDUE_MULT = 2.0
MODE = 0
MULTI_BONUS = 0.0
GROUP = True
NEW_PENALTY = 1e7
SHORT = 2048
SINGLE_FIRST = False
