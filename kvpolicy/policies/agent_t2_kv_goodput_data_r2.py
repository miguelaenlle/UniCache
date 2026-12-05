"""Session-aware aged LRU.

Each idle block gets key = idle_since + bonus, evict smallest key. Output
blocks are never reused, so they go first. A session that has sent only one
request rarely returns (14%), one that has sent two or more usually does
(~80%), so its blocks get a time bonus. Blocks already reused (shared
prefixes, session continuations) get a bonus per hit. The bonus is a time
credit, not a hard tier, so stale valuable blocks still age out.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> set of request ids seen
        self.sess_last = {}  # session -> last request id (cheap dedupe)
        self.multi_bonus = params.get("multi_bonus", 60000.0)
        self.hit_bonus = params.get("hit_bonus", 20000.0)
        self.shared_bonus = params.get("shared_bonus", 10000.0)
        self.hit_cap = params.get("hit_cap", 4)
        self.n_evict = {"output": 0, "single": 0, "multi": 0, "hit": 0}
        self.ev_hash = {}
        self.recomp = {}
        self.ev_cls = {}

    def on_cached(self, block, now):
        tag = self.ev_hash.pop(block.hash, None)
        if tag is not None:
            cls, t = tag
            gap = now - t
            b = "<10s" if gap < 10000 else "<30s" if gap < 30000 else "<120s" if gap < 120000 else ">=120s"
            self.recomp[cls + " " + b] = self.recomp.get(cls + " " + b, 0) + 1
        s = block.session
        if s is None or self.sess_last.get(s) == block.request:
            return
        self.sess_last[s] = block.request
        self.sess_reqs.setdefault(s, set()).add(block.request)

    def key(self, block, now):
        if block.is_output:
            return -1e15 + now
        k = now
        s = block.session
        nreq = len(self.sess_reqs.get(s, ())) if s is not None else 1
        if nreq >= 2:
            k += self.multi_bonus
        if block.hits:
            # hits on a one-request session's blocks come from other sessions
            hb = self.shared_bonus if nreq == 1 else self.hit_bonus
            k += hb * min(block.hits, self.hit_cap)
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output:
            cls = "output"
        elif block.hits:
            cls = "hit"
        elif block.session is not None and len(self.sess_reqs.get(block.session, ())) >= 2:
            cls = "multi"
        else:
            cls = "single"
        self.n_evict[cls] += 1
        if not block.is_output:
            age = now - (block.idle_since or now)
            a = "idle<15s" if age < 15000 else "idle<60s" if age < 60000 else "idle>=60s"
            d = "d<32" if block.depth < 32 else "d>=32"
            self.ev_hash[block.hash] = (cls + " " + a + " " + d, now)
            key = cls + " " + a + " " + d
            self.ev_cls[key] = self.ev_cls.get(key, 0) + 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[3], entry[4]
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"evicted_by_class": self.n_evict, "sessions": len(self.sess_reqs),
                "evicted": dict(sorted(self.ev_cls.items())),
                "recomputed_by_evict_class_and_gap": dict(sorted(self.recomp.items()))}
