"""Session-aware LRU.

Generated-token blocks go first (never reused). Prompt blocks are ranked by
the time they turned idle, adjusted by how soon their session is likely to
come back: most sessions stop after one turn, while a session that has
already had a follow-up nearly always has another, and sessions that have
come back quickly before tend to do so again.
"""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MULTI = 15000.0  # ms of extra life for sessions with >= 2 turns
GAP_WEIGHT = 2.0    # ms of life lost per ms of expected think time
GAP_PRIOR = 25000.0    # expected think time before a session has shown one
GAP_ALPHA = 0.3        # EMA weight of the newest gap
SHARED_BONUS = 60000.0  # extra life for blocks other sessions reuse


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.bonus_multi = params.get('bonus_multi', BONUS_MULTI)
        self.gap_weight = params.get('gap_weight', GAP_WEIGHT)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.n_shared = 0
        self.sess = {}  # session -> [turns, last request, last idle, gap EMA]

    def on_cached(self, block, now):
        s = self.sess.get(block.session)
        if s is None:
            self.sess[block.session] = [1, block.request, None, GAP_PRIOR]
        elif s[1] != block.request:
            s[0] += 1
            s[1] = block.request
            if s[2] is not None:
                g = now - s[2]
                s[3] = g if s[0] == 2 else s[3] + GAP_ALPHA * (g - s[3])

    def key(self, block, now):
        if block.is_output:
            return -1e18
        s = self.sess.get(block.session)
        if s is None:
            return now
        k = now - self.gap_weight * s[3]
        if s[0] >= 2:
            k += self.bonus_multi
        if block.hits >= s[0]:  # more hits than its own session explains
            self.n_shared += 1
            k += SHARED_BONUS
        return k

    def on_idle(self, block, now):
        s = self.sess.get(block.session)
        if s is not None:
            s[2] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {'shared_idle_events': self.n_shared}
