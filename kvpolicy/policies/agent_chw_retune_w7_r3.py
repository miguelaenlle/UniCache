"""Joint policy: output-first, hit-weighted LRU eviction; shortest-remaining-prefill
admission with aging so the tail does not starve."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 4000.0   # each past hit keeps a prompt block as if it idled this much later
HIT_CAP = 8
AGE_TOKENS_PER_MS = 0.1  # aging: one ms of waiting is worth this many prefill tokens
STARVE_MS = 40000.0      # past this wait, serve in arrival order ahead of everyone


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}                       # id -> stamp of live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> resident prompt blocks
        self.block_sess = {}
        self.calls = 0
        self.reordered = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1
            self.block_sess[block.id] = block.session

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18
        else:
            key = now + min(block.hits, HIT_CAP) * HIT_BONUS_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.block_sess.pop(block.id, None)
        if s is not None:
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
        self.calls += 1
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        keys = []
        for i, w in enumerate(waiting):
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            work = w.prompt_tokens - max(cached, w.computed_tokens)
            if work < 0:
                work = 0
            age = now - w.first_seen
            if age > STARVE_MS:
                keys.append((-1e12 - age, i))
            else:
                keys.append((work - age * AGE_TOKENS_PER_MS, i))
        keys.sort()
        out = [i for _, i in keys]
        if out[0] != 0:
            self.reordered += 1
        return out

    def stats(self):
        return {"calls": self.calls, "reordered": self.reordered,
                "sessions_tracked": len(self.sess_blocks)}
