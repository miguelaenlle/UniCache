"""Joint policy: output blocks first, then LRU with a bonus for reused blocks;
admission by estimated uncached prompt work with an age cap."""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 35000.0   # idle-time credit for a block that has been reused
AGE_CAP_MS = 20000.0     # requests waiting longer than this go first, FCFS
AGE_WEIGHT = 0.3        # tokens of credit per ms waited
FCFS = False
CACHE_W = 1.5


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_blocks = {}  # session -> live prompt blocks it computed
        self.live = {}         # block id -> session
        self.st = Counter()

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        return now + (HIT_BONUS_MS if block.hits else 0.0) - block.depth * 0.01

    def on_cached(self, block, now):
        self.st["cached_out" if block.is_output else "cached_prompt"] += 1
        self.st["nosession"] += block.session is None
        if not block.is_output and block.session is not None:
            self.live[block.id] = block.session
            self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        st = self.st
        st["hits"] += 1
        if was_idle:
            st["idle_hits"] += 1
            gap = now - (block.idle_since or now)
            st["gap_" + ("lt1s" if gap < 1e3 else "lt10s" if gap < 1e4 else "lt60s" if gap < 6e4 else "ge60s")] += 1
        st["hitd_" + ("lt32" if block.depth < 32 else "lt256" if block.depth < 256 else "ge256")] += 1
        if block.hits == 0:
            st["first_hits"] += 1

    def stats(self):
        return dict(self.st)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.live.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2 or FCFS:
            return list(range(len(waiting)))
        bs, sb = self.block_size, self.sess_blocks
        old, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if w.preempted or age > AGE_CAP_MS:
                old.append((w.first_seen, i))
            else:
                cached = min(w.prompt_tokens, sb.get(w.session, 0) * bs) if w.session is not None else 0
                rest.append((w.prompt_tokens - CACHE_W * cached -AGE_WEIGHT * age, i))
        old.sort()
        rest.sort()
        return [i for _, i in old] + [i for _, i in rest]
