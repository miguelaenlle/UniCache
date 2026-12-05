"""Eviction: rank idle blocks by an aging key = time turned idle + a bonus for
blocks likely to be reused (shared prefixes, sessions that continue).
Generated-token blocks are never reused, so they go first.
Admission: first come first served."""
import heapq
import math

from kvpolicy.api import Policy as Base

OUTPUT_KEY = -1e18
HIT_BONUS = 40000.0   # ms of extra life per doubling of reuse count
SESSION_BONUS = 0.0 # ms for a block of a session that has sent >1 request
AGE_MS = 1500.0          # waiting longer than this: served in arrival order


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> set-like count of requests seen
        self.last_req = {}
        self.hash_hits = {}  # prefix hash -> reuses ever seen (survives eviction)
        self.recached = 0
        self.gone = set()  # hashes of evicted prompt blocks
        self.n_hit_idle = 0
        self.n_idle = 0
        self.hit_depth = [0] * 8

    def _note_request(self, block):
        s = block.session
        if s is None:
            return
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1

    def on_cached(self, block, now):
        self._note_request(block)
        if block.hash in self.gone:
            # recomputed after eviction: a reuse we missed
            self.recached += 1
            self.hash_hits[block.hash] = self.hash_hits.get(block.hash, 0) + 1

    def key(self, block, now):
        if block.is_output:
            return OUTPUT_KEY + now
        k = now
        h = self.hash_hits.get(block.hash, 0)
        if h > 0:
            k += HIT_BONUS * math.log2(1 + h)
        if block.session is not None and self.sess_reqs.get(block.session, 0) > 1:
            k += SESSION_BONUS
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.n_idle += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.hash_hits[block.hash] = self.hash_hits.get(block.hash, 0) + 1
        d = block.depth
        self.hit_depth[min(7, d.bit_length())] += 1
        if was_idle:
            self.n_hit_idle += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.gone.add(block.hash)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def order(self, waiting, running, now):
        # Shortest remaining prompt first; requests waiting long go first in
        # arrival order so the tail does not grow.
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def rank(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen > AGE_MS:
                return (0, w.first_seen, i)
            return (1, w.prompt_tokens - w.computed_tokens, i)

        return sorted(range(len(waiting)), key=rank)

    def stats(self):
        multi = sum(1 for c in self.sess_reqs.values() if c > 1)
        return {"hashes_hit": len(self.hash_hits), "recached_hit_hashes": self.recached,
                "sessions": len(self.sess_reqs), "multi": multi,
                "idle_events": self.n_idle, "hits_on_idle": self.n_hit_idle,
                "hit_depth_log2": self.hit_depth}
