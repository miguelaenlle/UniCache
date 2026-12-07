"""Time-shifted LRU: output blocks go first; prompt blocks are ranked by when
they turned idle plus a bonus for blocks likely to be reused."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base


def bucket(x, edges):
    for e in edges:
        if x < e:
            return "<%s" % e
    return ">=%s" % edges[-1]


class Policy(Base):
    MULTI_BONUS = 240000.0   # ms: session already had 2+ requests
    SHARED_BONUS = 800000.0  # ms per doubling of a block's hits (from 2 on)
    # bonus by the session's last gap between turns (ms): (upper edge, bonus)
    GAP_BONUS = ((30000, 240000.0), (120000, 240000.0), (600000, 0.0),
                 (1e18, 0.0))
    TURN_BONUS = 0.0  # ms per doubling of the session's request count
    LEN_PENALTY = -50.0 # ms per block of the request's prompt

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_reqs = defaultdict(int)
        self.sess_last_req = {}
        self.sess_last_idle = {}
        self.req_len = {}
        self.sess_gap = {}
        self.sess_gap_ms = {}
        self.c = defaultdict(int)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        s = block.session
        if s is not None and self.sess_reqs[s] >= 2:
            k += self.TURN_BONUS * math.log2(self.sess_reqs[s] - 1)
            g = self.sess_gap_ms.get(s)
            if g is None:
                k += self.MULTI_BONUS
            else:
                for edge, bonus in self.GAP_BONUS:
                    if g < edge:
                        k += bonus
                        break
        if block.hits >= 1:
            k += self.SHARED_BONUS * math.log2(1 + block.hits)
        r = block.request
        if r not in self.req_len:
            # blocks turn idle tail first: the first one gives the prompt length
            self.req_len[r] = block.depth + 1
        k -= self.LEN_PENALTY * self.req_len[r]
        return k

    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        if self.sess_last_req.get(s) != block.request:
            self.sess_last_req[s] = block.request
            self.sess_reqs[s] += 1
            n = self.sess_reqs[s]
            self.c["req_turn " + bucket(n, [2, 3, 6, 21])] += 1
            if n >= 2 and s in self.sess_last_idle:
                self.sess_gap_ms[s] = now - self.sess_last_idle[s]
                g = bucket((now - self.sess_last_idle[s]) / 1000, [30, 120, 600])
                self.c["gap_s " + g] += 1
                if s in self.sess_gap:
                    self.c["gap_prev %s -> %s" % (self.sess_gap[s], g)] += 1
                self.sess_gap[s] = g

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_last_idle[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if not block.is_output and block.session is not None:
            n = self.sess_reqs[block.session]
            self.c["hit_owner_turns " + bucket(n, [2, 3, 6])] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output and block.idle_since is not None:
            self.c["ev_age_s " + bucket((now - block.idle_since) / 1000,
                                        [10, 30, 60, 120, 300, 600])] += 1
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
        return dict(sorted(self.c.items()))
