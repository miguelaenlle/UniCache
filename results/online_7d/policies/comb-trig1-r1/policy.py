"""Joint policy.
Eviction: idle blocks by idle time, where each past hit (up to HITS_CAP) and belonging to
a session with more than one request each count as idle PROTECT_MS later.
Admission: cheapest uncached prompt first, with aging so long waits are bounded."""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_TOK_PER_MS = 0.15  # a request waiting 10 s gains 1,500 tokens of priority
STARVE_MS = 35000.0    # past this wait a request goes ahead of everyone, oldest first
PROTECT_MS = 90000.0
HITS_CAP = 6


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # insertion-ordered: oldest idle first
        self.heap = []
        self.idle = {}       # id -> stamp of live heap entry
        self.seq = 0
        self.sess_reqs = {}                  # session -> (last request, count)

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if not block.is_output and s is not None:
            last = self.sess_reqs.get(s)
            if last is None:
                self.sess_reqs[s] = (block.request, 1)
            elif last[0] != block.request:
                self.sess_reqs[s] = (block.request, last[1] + 1)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        r = self.sess_reqs.get(block.session)
        tier = min(block.hits, HITS_CAP) + (1 if r is not None and r[1] > 1 else 0)
        heapq.heappush(self.heap, (now + PROTECT_MS * tier, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))  # output blocks first: never reused
        heap, idle = self.heap, self.idle
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                v.append(bid)
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        keys = []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if w.preempted or waited > STARVE_MS:
                keys.append((-1e18 - waited, i))  # oldest first, ahead of everyone
                continue
            cost = max(w.prompt_tokens - w.computed_tokens, bs)
            keys.append((cost - AGE_TOK_PER_MS * waited, i))
        keys.sort()
        return [i for _, i in keys]
