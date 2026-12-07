"""Eviction: idle blocks by the time they went idle (LRU), with prompt blocks of
sessions whose last turn gap (previous request idle -> next request cached) was
under `short_gap_ms` treated as idle `multi_bonus_ms` later (they are likely to
come back soon).
Admission: shortest estimated uncached prompt first, with aging."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []         # (key, seq, id, stamp) for idle blocks
        self.live = {}         # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_cached = {}  # session -> prompt blocks of it in the cache
        self.last_req = {}     # session -> last request id seen
        self.sess_last_idle = {}  # session -> last time one of its prompt blocks went idle
        self.sess_gap = {}     # session -> its last turn gap, ms
        self.short_gap_ms = 90000.0
        self.multi_bonus_ms = 120000.0
        self.age_tokens_per_ms = 0.3

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            return
        ss = block.session
        if ss is not None:
            self.sess_cached[ss] = self.sess_cached.get(ss, 0) + 1
            r = block.request
            if self.last_req.get(ss) != r:
                self.last_req[ss] = r
                t = self.sess_last_idle.get(ss)
                if t is not None:
                    self.sess_gap[ss] = now - t

    def on_idle(self, block, now):
        k = now
        if not block.is_output and block.session is not None:
            self.sess_last_idle[block.session] = now
            # protect only sessions whose last turn came back quickly: most
            # turn gaps are minutes, far beyond the cache's lifetime
            g = self.sess_gap.get(block.session)
            if g is not None and g < self.short_gap_ms:
                k += self.multi_bonus_ms
        self.seq += 1
        self.live[block.id] = block.stamp
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.live.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output and block.session is not None:
            c = self.sess_cached.get(block.session, 0) - 1
            if c > 0:
                self.sess_cached[block.session] = c
            else:
                self.sess_cached.pop(block.session, None)
        self.live.pop(block.id, None)

    def select_victims(self, n, now):
        v = []
        heap, live = self.heap, self.live
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                v.append(bid)
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        # shortest estimated uncached prompt first, with aging so that long
        # prompts are not starved
        sc = self.sess_cached
        bs = self.block_size
        a = self.age_tokens_per_ms
        keys = []
        for i, w in enumerate(waiting):
            c = sc.get(w.session, 0) * bs if w.session is not None else 0
            k = max(w.prompt_tokens - c, 0) - a * (now - w.first_seen)
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]
