"""Evict by how likely a block is to be reused soon; LRU within a class.

Measured on this traffic: most sessions send one request and never return,
but a session that has returned once usually keeps going, and the more turns
it has had the likelier it continues. Output blocks are never reused.
Blocks already reused (shared prefixes, earlier turns) are kept like those
of returning sessions.

Each block gets a key when it turns idle and the smallest key goes first:
  output blocks                  -inf
  one-request session            idle time
  returning session or reused    idle time + huge + TURN_MS * turns
                                 - GAP_W * that session's usual gap between turns
"""
import heapq

from kvpolicy.api import Policy as Base

PROTECT_MS = 1e12  # returning sessions outrank every one-request session
TURN_MS = 10e3     # extra ms per request seen, up to TURN_CAP
TURN_CAP = 10
GAP_W = 1.0     # sessions with long gaps between turns go sooner
HIT_MS = 10e3      # extra ms per earlier reuse of the block, up to HIT_CAP
HIT_CAP = 10
GAP_ALPHA = 0.5   # EWMA weight of the newest gap


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        # session -> [current request, requests seen, last idle ms, gap estimate ms]
        self.sess = {}

    def on_cached(self, block, now):
        if block.is_output or block.session is None:
            return
        sr = self.sess.get(block.session)
        if sr is None:
            self.sess[block.session] = [block.request, 1, None, None]
        elif sr[0] != block.request:
            sr[0] = block.request
            sr[1] += 1
            if sr[2] is not None:
                g = now - sr[2]
                sr[3] = g if sr[3] is None else sr[3] + GAP_ALPHA * (g - sr[3])

    def key(self, block, now):
        if block.is_output:
            return -1e15
        sr = self.sess.get(block.session)
        if sr is not None and block.request == sr[0]:
            sr[2] = now
        if block.hits == 0 and (sr is None or sr[1] < 2):
            return now
        key = now + PROTECT_MS + HIT_MS * min(block.hits, HIT_CAP)
        if sr is not None:
            key += TURN_MS * min(sr[1], TURN_CAP)
            if sr[3] is not None:
                key -= GAP_W * sr[3]
        return key

    def on_idle(self, block, now):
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
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims
