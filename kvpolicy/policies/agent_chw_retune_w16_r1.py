"""Joint policy: eviction ranks idle blocks by a key fixed when they turn idle
(output blocks first, then LRU with a bonus for blocks that were reused).
Admission: FCFS."""
import heapq

from kvpolicy.api import Policy as Base

HIT_CREDIT = 2.0  # per reuse, capped
HIT_CAP = 8
SESSION_CREDIT = 2.0  # blocks of sessions already past their first turn
MULTI_TURNS = 2
AGE_LIMIT_MS = 1500.0    # requests waiting longer than this go first, FCFS


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.clock = 0.0
        self.hit_depth = [0] * 5
        self.hits_hist = [0] * 10
        self.gap_hist = [0] * 5
        self.busy_hits = 0
        self.sessions = {}
        self.reorders = 0
        self.turns = {}  # session -> requests seen in the queue
        self.last = {}   # session -> latest request seen
        self.evict_hits = [0] * 10

    def key(self, block, now):
        if block.is_output:
            return -1e18
        # GDSF-style: priority is the eviction clock plus a reuse-earned credit
        k = self.clock + 1.0 + HIT_CREDIT * min(block.hits, HIT_CAP)
        if block.session is not None and self.turns.get(block.session, 0) >= MULTI_TURNS:
            k += SESSION_CREDIT
        return k

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        d = block.depth
        b = 0 if d < 64 else 1 if d < 128 else 2 if d < 256 else 3 if d < 512 else 4
        self.hit_depth[b] += 1
        h = min(block.hits, 9)
        self.hits_hist[h] += 1
        if was_idle:
            gap = now - block.idle_since
            g = 0 if gap < 1000 else 1 if gap < 5000 else 2 if gap < 20000 else 3 if gap < 60000 else 4
            self.gap_hist[g] += 1
        else:
            self.busy_hits += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.evict_hits[min(block.hits, 9)] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            k, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
                if k > self.clock:
                    self.clock = k
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        # Shortest expected prefill first: follow-up turns of a known session
        # mostly hit the cache. Old requests keep FCFS to protect the tail.
        first, last, turns = self.sessions, self.last, self.turns
        for w in waiting:
            s = w.session
            if s is not None and last.get(s) != w.request:
                last[s] = w.request
                turns[s] = turns.get(s, 0) + 1
                if s not in first:
                    first[s] = w.request
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def cost(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen > AGE_LIMIT_MS:
                return (0, w.first_seen)
            work = w.prompt_tokens - w.computed_tokens
            if w.session is not None and first[w.session] != w.request:
                work *= 0.1
            return (1, work)

        self.reorders += 1
        return sorted(range(len(waiting)), key=cost)

    def stats(self):
        return {"hit_depth": self.hit_depth, "hits_hist": self.hits_hist,
                "gap_hist": self.gap_hist, "busy_hits": self.busy_hits,
                "evict_hits": self.evict_hits}
