"""Joint policy: session-aware eviction (predicted next use), queue ordering.

Eviction: each idle block gets a key fixed when it turns idle; smallest key goes
first. Generated-token blocks are never reused, so they go before anything else.
Prompt blocks are ranked by when their session is expected to send its next
turn (idle time + that session's typical think time); within a request the
tail goes before the head so the surviving prefix stays usable.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        # per-session think time
        self.sess_end = {}    # session -> time its last request's blocks turned idle
        self.sess_gap = {}    # session -> EWMA of gaps
        self.sess_seen = set()  # requests already shown to order()
        self.gaps = []
        self.global_gap = 20000.0
        self.gapc = 0.5
        self.sess_req = {}      # session -> latest request that cached a block
        self.sess_idle = {}     # session -> {id: block} of its idle prompt blocks
        self.dead = True
        self.n_dead = 0
        self.bsess = {}         # cached prompt block id -> session
        self.sess_cached = {}   # session -> prompt blocks it has in the cache
        self.waiting_sess = set()  # sessions with a request in the queue
        self.age_ms = 0.1     # ordering: ms of waiting worth one uncached token
        self.protect = True

    # ---- cache ----
    def gap_est(self, s):
        g = self.sess_gap.get(s)
        return self.global_gap if g is None else g

    def key(self, block, now):
        if block.is_output:
            return (0, 0.0, 0)
        s = block.session
        if s is None:
            return (1, now, -block.depth)
        return (1, now - self.gapc * self.gap_est(s), -block.depth)

    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.bsess[block.id] = s
            self.sess_cached[s] = self.sess_cached.get(s, 0) + 1
            if self.sess_req.get(s) != block.request:
                # A new turn has taken what it could from the cache; this
                # session's blocks still idle are past where the prompts diverge.
                self.sess_req[s] = block.request
                si = self.sess_idle.get(s)
                if si and self.dead:
                    for b in si.values():
                        if b.hits == 0 and self.idle.get(b.id) == b.stamp:
                            self.n_dead += 1
                            self.seq += 1
                            heapq.heappush(self.heap, ((-1, 0.0, -b.depth), self.seq, b.id, b.stamp))

    def on_idle(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.sess_end[s] = now
            si = self.sess_idle.get(s)
            if si is None:
                si = self.sess_idle[s] = {}
            si[block.id] = block
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        si = self.sess_idle.get(block.session)
        if si:
            si.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        si = self.sess_idle.get(block.session)
        if si:
            si.pop(block.id, None)
        s = self.bsess.pop(block.id, None)
        if s is not None:
            self.sess_cached[s] -= 1

    def select_victims(self, n, now):
        # Blocks of sessions with a request in the queue are about to be hit:
        # pass over them unless nothing else is left.
        victims, heap, idle = [], self.heap, self.idle
        bsess, waiting = self.bsess, self.waiting_sess
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if bsess.get(bid) in waiting:
                deferred.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n:
            deferred.sort()
            for e in deferred[:n - len(victims)]:
                del idle[e[2]]
                victims.append(e[2])
            deferred = [e for e in deferred if e[2] in idle]
        for e in deferred:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def note_arrival(self, w):
        s = w.session
        if s is None:
            return
        end = self.sess_end.get(s)
        if end is not None and w.first_seen > end:
            g = w.first_seen - end
            self.gaps.append(g)
            old = self.sess_gap.get(s)
            self.sess_gap[s] = g if old is None else 0.5 * old + 0.5 * g

    def order(self, waiting, running, now):
        seen = self.sess_seen
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                self.note_arrival(w)
        if self.protect:
            self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if not self.age_ms or len(waiting) < 2:
            return list(range(len(waiting)))
        # Cheapest first by uncached prompt tokens, with waiting time credited
        # so nothing starves.
        bs, sc, a = self.block_size, self.sess_cached, self.age_ms
        def cost(i):
            w = waiting[i]
            c = w.prompt_tokens - bs * sc.get(w.session, 0) if w.session is not None else w.prompt_tokens
            return max(c, 0) - (now - w.first_seen) / a
        return sorted(range(len(waiting)), key=cost)

    def stats(self):
        g = sorted(self.gaps)
        q = lambda p: round(g[int(p * (len(g) - 1))]) if g else None
        return {"gaps": len(g), "gap_p10": q(0.1), "gap_p50": q(0.5),
                "gap_p90": q(0.9), "gap_p99": q(0.99),
                "gap_mean": round(sum(g) / len(g)) if g else None,
                "sessions": len(self.sess_end), "dead_marked": self.n_dead}
