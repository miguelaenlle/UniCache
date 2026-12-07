"""Least recently idle, with a head start per class of block.

A block's key is the time it turned idle plus a bonus for its class; the
smallest key is evicted first. A bonus of B seconds lets a block outlive plain
LRU blocks by about B seconds, so the bonuses trade the expected reuse of each
class against the cache time it costs:
  output blocks          never reused: evicted first
  cold prompt blocks     never hit, content new; deeper blocks are reused
                         less often (a later request shares a prompt's head)
  warm prompt blocks     hit once, or content came back after an eviction
  multi-turn sessions    sessions that sent a follow-up resend the whole
                         previous prompt minutes later, about half the time
  hot shared prefixes    hit several times
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

S = 1000.0
HOT_HITS = 2
COLD = ((512, 0 * S), (256, 10 * S), (64, 30 * S), (0, 120 * S))  # (min depth, bonus)
WARM = 1000 * S
MULTI = 120 * S
MULTI_HEAD = 128   # blocks of a multi-turn prompt kept long
MULTI_TAIL = 60 * S
HOT = 1800 * S
OUTPUT = -1e12
GHOST_MAX = 400_000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}       # block id -> stamp of its live heap entry
        self.seq = 0
        self.ghost = {}      # hashes of evicted prompt blocks, oldest first
        self.recurred = set()
        self.sess = {}       # session -> [last request, requests]
        self.c = Counter()

    def bonus(self, block):
        if block.is_output:
            return OUTPUT, "out"
        if block.hits >= HOT_HITS:
            return HOT, "hot"
        st = self.sess.get(block.session)
        if st is not None and st[1] >= 2:
            if block.depth < MULTI_HEAD:
                return MULTI, "multihead"
            return MULTI_TAIL, "multi"
        if block.hits >= 1 or block.id in self.recurred:
            return WARM, "warm"
        for d, b in COLD:
            if block.depth >= d:
                return b, "cold%d" % d

    def on_cached(self, block, now):
        if block.is_output:
            return
        g = self.ghost.pop(block.hash, None)
        if g is not None:
            self.recurred.add(block.id)
            if g[1] == block.session:
                self.c["recur_ss_gap_min %d" % min(int((now - g[0]) / 60000), 9)] += 1
        st = self.sess.get(block.session)
        if st is None:
            self.sess[block.session] = [block.request, 1]
        elif st[0] != block.request:
            st[0] = block.request
            st[1] += 1

    def on_idle(self, block, now):
        b, cls = self.bonus(block)
        self.c["idle_" + cls] += 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (now + b, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        st = self.sess.get(block.session)
        if st is not None and st[0] != block.request and was_idle:
            self.c["hit_later_req_of_sess"] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            cls = self.bonus(block)[1]
            if block.idle_since is not None:
                self.c["evage_%s %d" % (cls, min(int((now - block.idle_since) / 60000), 9))] += 1
            self.recurred.discard(block.id)
            self.ghost[block.hash] = (now, block.session)
            if len(self.ghost) > GHOST_MAX:
                del self.ghost[next(iter(self.ghost))]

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
