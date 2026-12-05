"""Output blocks first (never reused). Prompt blocks: LRU on a priority clock,
with a time bonus for blocks reused before (shared prefixes) and for blocks of
sessions that have already come back (multi-turn). FCFS admission."""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.hit_bonus = params.get("hit_bonus", 25000.0)
        self.hit_cap = params.get("hit_cap", 1023)
        self.sess_bonus = params.get("sess_bonus", 0.0)
        self.rate_h = params.get("rate_h", 0.0)
        self.cold_penalty = params.get("cold_penalty", 0.0)
        self.depth_w = params.get("depth_w", 0.0)
        self.ghost = {}  # hash -> hits of earlier, evicted copies of the block
        self.max_wait = params.get("max_wait", 1000.0)
        self.qlen_hist = [0] * 10
        self.gap_hist = [0] * 5
        self.ev_age = [0] * 5
        self.hit_depth = [0] * 10
        self.hit_cls = {}
        self.ev_cls = {}
        self.sess_reqs = {}   # session -> set of request ids seen (capped)
        self.last_req = {}    # session -> last request id seen

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        k = now - self.depth_w * block.depth
        h = block.hits + self.ghost.get(block.hash, 0)
        if h:
            k += self.hit_bonus * math.log2(1 + min(h, self.hit_cap))
        s = block.session
        if s is not None and self.sess_reqs.get(s, 1) >= 2:
            k += self.sess_bonus
        elif block.hits == 0:
            k -= self.cold_penalty
        return (1, k)

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle:
            gap = now - block.idle_since
            b = 0 if gap < 1000 else 1 if gap < 10000 else 2 if gap < 60000 else 3 if gap < 300000 else 4
            self.gap_hist[b] += 1
            s = block.session
            cls = "multi" if s is not None and self.sess_reqs.get(s, 1) >= 2 else ("shared" if block.hits > 1 else "cold")
            self.hit_cls[cls] = self.hit_cls.get(cls, 0) + 1
            self.hit_depth[min(block.depth // 256, 9)] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.hits:
            if len(self.ghost) > 200000:
                self.ghost.clear()
            self.ghost[block.hash] = self.ghost.get(block.hash, 0) + block.hits
        if not block.is_output:
            s = block.session
            cls = "multi" if s is not None and self.sess_reqs.get(s, 1) >= 2 else ("shared" if block.hits > 0 else "cold")
            self.ev_cls[cls] = self.ev_cls.get(cls, 0) + 1
            gap = now - block.idle_since
            b = 0 if gap < 1000 else 1 if gap < 10000 else 2 if gap < 60000 else 3 if gap < 300000 else 4
            self.ev_age[b] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        """Shortest remaining prompt first; requests waiting longer than
        `max_wait` ms go first in arrival order so the tail does not grow."""
        n = len(waiting)
        self.qlen_hist[min(n, 9)] += 1
        if n < 2:
            return list(range(n))
        mw = self.max_wait
        old = [i for i in range(n) if now - waiting[i].first_seen >= mw]
        young = [i for i in range(n) if now - waiting[i].first_seen < mw]
        young.sort(key=lambda i: waiting[i].prompt_tokens - waiting[i].computed_tokens)
        return old + young

    def stats(self):
        multi = sum(1 for v in self.sess_reqs.values() if v >= 2)
        return {"sessions": len(self.sess_reqs), "multi_sessions_seen": multi,
                "qlen_hist": self.qlen_hist, "gap_hist": self.gap_hist,
                "ev_age": self.ev_age, "hit_depth": self.hit_depth,
                "hit_cls": self.hit_cls, "ev_cls": self.ev_cls}
