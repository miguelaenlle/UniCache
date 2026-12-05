"""Eviction: generated-token blocks first (never reused), then prompt blocks by
recency, with bonuses for blocks that have been reused and for blocks of
sessions that have already sent more than one request. Admission: FCFS."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 40000.0
HIT_CAP = 4
MULTI_BONUS_MS = 30000.0
HEAD_DEPTH = 64  # first 1k tokens: reused about twice as often
HEAD_BONUS_MS = 30000.0
AGE_MS = 1500.0
RETURN_DISCOUNT = 0.2  # a session's later turns mostly hit the cache


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.last_req = {}  # session -> last request seen
        self.nreq = {}      # session -> requests seen
        self.first_hits = [0, 0]  # first reuse of a block: [single session, multi session]
        self.fresh_idle = [0, 0]
        self.idle_at = {}
        self.ev_n = 0
        self.ev_age = 0.0
        self.dhit = [0] * 8
        self.didle = [0] * 8

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.nreq[s] = self.nreq.get(s, 0) + 1

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_BONUS_MS * min(block.hits, HIT_CAP)
        if self.nreq.get(block.session, 0) > 1:
            k += MULTI_BONUS_MS
        if block.depth < HEAD_DEPTH:
            k += HEAD_BONUS_MS
        return k

    def on_idle(self, block, now):
        self.seq += 1
        if block.hits == 0 and not block.is_output:
            self.fresh_idle[self.nreq.get(block.session, 0) > 1] += 1
            self.didle[min(block.depth // 64, 7)] += 1
        self.idle[block.id] = block.stamp
        if not block.is_output:
            self.idle_at[block.id] = now
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle and block.hits == 1:
            self.first_hits[self.nreq.get(block.session, 0) > 1] += 1
            self.dhit[min(block.depth // 64, 7)] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_at.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        if victims:
            self.ev_n += 1
            self.ev_age += now - self.idle_at.get(victims[-1], now)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        """Preempted and long-waiting requests first, then the least prompt work left."""
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def rank(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen > AGE_MS:
                return (0, w.first_seen)
            work = w.prompt_tokens - w.computed_tokens
            if self.nreq.get(w.session, 0) > 0:
                work *= RETURN_DISCOUNT
            return (1, work)
        return sorted(range(len(waiting)), key=rank)

    def stats(self):
        return {"first_hits": self.first_hits, "fresh_idle": self.fresh_idle,
                "evict_age_ms": self.ev_age / max(1, self.ev_n),
                "sessions": len(self.nreq), "dhit": self.dhit, "didle": self.didle,
                "multi_sessions": sum(1 for v in self.nreq.values() if v > 1)}
