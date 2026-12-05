"""LRU with small handicaps for blocks unlikely to be reused.

Key = time the block turned idle minus a handicap; smallest key goes first.
  - generated-token blocks are never reused: large handicap;
  - prompt blocks of a session seen only once and never hit: most such
    sessions are single-turn, so a moderate handicap;
  - blocks hit by other requests (shared prefixes) get a small credit.
"""
import heapq

from kvpolicy.api import Policy as Base

PEN_OUT = 10 ** 9
PEN_NEW = 6000.0
PEN_SHORT = PEN_NEW  # short single-shot prompts (a separate handicap did not help)
SHORT = 32           # blocks (512 tokens)
CREDIT_HIT = 0.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_req = {}     # session -> latest request
        self.multi = set()     # sessions with more than one request
        self.req_len = {}      # request -> prompt blocks computed

    def on_cached(self, block, now):
        if not block.is_output:
            r = block.request
            if block.depth + 1 > self.req_len.get(r, 0):
                self.req_len[r] = block.depth + 1
        s = block.session
        if s is None:
            return
        r = self.sess_req.get(s)
        if r != block.request:
            if r is not None:
                self.multi.add(s)
            self.sess_req[s] = block.request

    def key(self, block, now):
        if block.is_output:
            return now - PEN_OUT
        if block.hits == 0 and block.session not in self.multi:
            if self.req_len.get(block.request, 0) < SHORT:
                return now - PEN_SHORT
            return now - PEN_NEW
        return now + CREDIT_HIT * min(block.hits, 10)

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
                del idle[bid]
                victims.append(bid)
        return victims
