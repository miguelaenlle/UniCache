"""Frequency-weighted LRU eviction with deepest-first tie-breaking; admission puts
requests whose session still has cached prompt blocks ahead (their prefill is mostly
a cache hit), otherwise first come first served. One object decides both."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_MS = 7000.0    # each past hit buys a block this much extra time in the cache
HIT_CAP = 3
DEPTH_MS = 5.0     # deeper blocks leave sooner (losing a shallow one strands the rest)
SESS_MS = 20000.0  # bonus for blocks of sessions with more than one request
OUT_KEY = -1e18    # generated-token blocks are never reused: evict them first
SIGN = -1          # -1: longest first
AGE = 20.0        # admission: prompt tokens (not cached by the session) forgiven per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.sess_blocks = Counter()  # session -> cached prompt blocks it computed
        self.jumps = 0
        self.sess_reqs = {}  # session -> requests seen
        self.seen = set()

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            key = OUT_KEY
        else:
            key = now + HIT_MS * min(block.hits, HIT_CAP) - DEPTH_MS * block.depth
            if self.sess_reqs.get(block.session, 0) >= 2:
                key += SESS_MS
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, -block.depth, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if not block.is_output and s is not None:
            c = self.sess_blocks[s] - 1
            if c > 0:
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
        n = len(waiting)
        seen, sr = self.seen, self.sess_reqs
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                if w.session is not None:
                    sr[w.session] = sr.get(w.session, 0) + 1
        if n < 2:
            return list(range(n))
        if AGE is None:
            return list(range(n))
        bs, sb = self.block_size, self.sess_blocks

        def key(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            left = w.prompt_tokens - sb.get(w.session, 0) * bs
            return SIGN * max(left, 0) - AGE * (now - w.first_seen)
        out = sorted(range(n), key=key)
        if out[0] != 0:
            self.jumps += 1
        return out

    def stats(self):
        return {"jumps": self.jumps}
