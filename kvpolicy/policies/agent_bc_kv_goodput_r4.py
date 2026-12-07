"""Output blocks first; prompt blocks by idle time plus bonuses.

A block's key is fixed when it turns idle: the idle time, pushed later by
HIT_BONUS ms per past hit (capped), so shared prefixes outlive one-off tails,
and by FAST_BONUS if its session's last gap between turns was under FAST_GAP,
since such sessions tend to come back quickly again.
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS = 45000.0
HIT_CAP = 3
FAST_BONUS = 30000.0
FAST_GAP = 90000.0
SLOW_PEN = 15000.0
SLOW_GAP = 300000.0
SHARED_BONUS = 0.0
T1_PEN = 0.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess = {}  # session -> [last request, last idle time, last gap]
        self.n_fast = 0
        self.n_shared = 0
        self.req_turn = {}  # request -> its turn number in its session

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_BONUS * min(block.hits, HIT_CAP)
        s = self.sess.get(block.session)
        if s is not None:
            if s[3] == 1 and block.hits == 0:
                k -= T1_PEN
            if s[2] is not None:
                if s[2] < FAST_GAP:
                    k += FAST_BONUS
                elif s[2] > SLOW_GAP:
                    k -= SLOW_PEN
            # More hits than later turns of its own session: shared prefix.
            later = s[3] - self.req_turn.get(block.request, s[3])
            if block.hits > later:
                k += SHARED_BONUS
                self.n_shared += 1
        return k

    def on_cached(self, block, now):
        s = self.sess.get(block.session)
        if s is None:
            self.sess[block.session] = [block.request, None, None, 1]
            self.req_turn[block.request] = 1
        elif s[0] != block.request:
            if s[1] is not None:
                s[2] = now - s[1]
                if s[2] < FAST_GAP:
                    self.n_fast += 1
            s[0] = block.request
            s[3] += 1
            self.req_turn[block.request] = s[3]

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = self.sess.get(block.session)
        if s is not None and s[0] == block.request:
            s[1] = now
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
        return {"fast_turns": self.n_fast, "shared_idles": self.n_shared}
