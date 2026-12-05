"""Joint policy: frequency-aware eviction (output blocks first, then by idle
time plus a bonus per past reuse), shortest-uncached-prompt-first admission
with an aging cap so no request waits long."""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    HIT_BONUS = 20000.0   # ms of extra life per past hit (capped)
    AGE_RATE = 0.0       # tokens of priority credit per ms waited
    MAX_HITS = 8
    SESS_BONUS = 0.0      # ms of extra life for blocks of multi-turn sessions
    AGE_CAP = 5000.0      # ms; past this, a waiting request goes first in FCFS order

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.hits_by_prior = [0] * 6
        self.sess_blocks = {}  # session -> cached prompt blocks it computed
        self.sess_last = {}    # session -> (last request seen, requests seen)
        self.req_blocks = {}   # request -> {depth: prompt block it computed, still cached}
        self.orphans = []      # (id, stamp) of blocks whose prefix was evicted
        self.n_orphans = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if not block.is_output:
            self.req_blocks.setdefault(block.request, {})[block.depth] = block
        if s is not None and not block.is_output:
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1
            last = self.sess_last.get(s)
            if last is None or last[0] != block.request:
                self.sess_last[s] = (block.request, (last[1] + 1) if last else 1)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + self.HIT_BONUS * min(block.hits, self.MAX_HITS)
        last = self.sess_last.get(block.session)
        if last is not None and last[1] >= 2:
            k += self.SESS_BONUS  # multi-turn session: its next turn will reuse this
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.hits_by_prior[min(block.hits, 5)] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        chain = self.req_blocks.get(block.request)
        if chain is not None and chain.pop(block.depth, None) is not None:
            # deeper blocks of the same prompt can no longer be reached: evict them first
            d = block.depth
            deeper = [k for k in chain if k > d]
            for k in deeper:
                b = chain.pop(k)
                self.orphans.append((b.id, b.stamp))
            if not chain:
                del self.req_blocks[block.request]
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle, orphans = [], self.heap, self.idle, self.orphans
        while orphans and len(victims) < n:
            bid, stamp = orphans.pop()
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.n_orphans += 1
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        old, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > self.AGE_CAP:
                old.append(i)
            else:
                rest.append(i)
        sb, bs = self.sess_blocks, 2 * self.block_size

        rate = self.AGE_RATE

        def uncached(i):
            w = waiting[i]
            return (w.prompt_tokens - w.computed_tokens - bs * sb.get(w.session, 0)
                    - rate * (now - w.first_seen))

        rest.sort(key=uncached)
        return old + rest

    def stats(self):
        return {"hits_by_prior_hits": self.hits_by_prior, "orphans_evicted": self.n_orphans}
