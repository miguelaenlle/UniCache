"""Joint policy: shortest-estimated-prefill-first admission, and eviction that
drops generated-token blocks first, then prompt blocks ranked by idle time
with a bonus for sessions that have come back before and for shared blocks."""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle generated-token blocks, oldest first
        self.heap = []       # idle prompt blocks: (key, seq, id, stamp)
        self.idle = {}       # id -> stamp of live heap entry
        self.seq = 0
        self.live = {}       # session -> set of cached prompt depths
        self.last_req = {}   # session -> last request seen
        self.turns = {}      # session -> requests seen
        self.turn_bonus = params.get("turn_bonus", 100000.0)
        self.share_bonus = params.get("share_bonus", 200000.0)
        self.out_cnt = {}    # running request -> generated blocks so far
        self.sess_out = {}   # session -> smoothed generated blocks per turn
        self.out_w = params.get("out_w", 128.0)
        self.out_default = params.get("out_default", 9.0)
        self.bsess = {}      # idle prompt block id -> session
        self.waiting_sess = set()
        self.deferred = 0
        self.calls = 0
        self.reordered = 0

    # ---- cache ----
    def on_cached(self, block, now):
        sess = block.session
        if sess is None:
            return
        if self.last_req.get(sess) != block.request:
            self.last_req[sess] = block.request
            self.turns[sess] = self.turns.get(sess, 0) + 1
        if block.is_output:
            self.out_cnt[block.request] = self.out_cnt.get(block.request, 0) + 1
        else:
            s = self.live.get(sess)
            if s is None:
                s = self.live[sess] = set()
            s.add(block.depth)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            c = self.out_cnt.pop(block.request, None)
            if c is not None and block.session is not None:
                p = self.sess_out.get(block.session)
                self.sess_out[block.session] = c if p is None else 0.5 * (p + c)
            return
        key = now
        if block.session is not None:
            t = self.turns.get(block.session, 0)
            if t >= 2:
                key += self.turn_bonus * min(t - 1, 3)
        if block.hits:
            key += self.share_bonus
        self.seq += 1
        self.idle[block.id] = block.stamp
        self.bsess[block.id] = block.session
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        self.bsess.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.bsess.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = self.live.get(block.session)
            if s is not None:
                s.discard(block.depth)
                if not s:
                    del self.live[block.session]

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        heap, idle, wait = self.heap, self.idle, self.waiting_sess
        deferred = []
        while heap and len(v) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if self.bsess.get(bid) in wait:
                    deferred.append(e)
                    continue
                del idle[bid]
                v.append(bid)
        for e in deferred:
            if len(v) < n:
                del idle[e[2]]
                v.append(e[2])
            else:
                heapq.heappush(heap, e)
        if deferred:
            self.deferred += 1
        return v

    # ---- queue ----
    def cached_tokens(self, w):
        s = self.live.get(w.session) if w.session is not None else None
        if not s:
            return 0
        d = 0
        limit = w.prompt_tokens // self.block_size
        while d < limit and d in s:
            d += 1
        return d * self.block_size

    def order(self, waiting, running, now):
        self.calls += 1
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            work = w.prompt_tokens - self.cached_tokens(w)
            if self.out_w:
                work += self.out_w * self.sess_out.get(w.session, self.out_default)
            keys.append((0 if w.preempted else 1, work, i))
        keys.sort()
        res = [k[2] for k in keys]
        if res != list(range(len(waiting))):
            self.reordered += 1
        return res

    def stats(self):
        return {"calls": self.calls, "reordered": self.reordered, "deferred": self.deferred,
                "sessions": len(self.turns),
                "multi_turn_sessions": sum(1 for c in self.turns.values() if c > 1)}
