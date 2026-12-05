"""Joint policy.

Eviction: generated-token blocks first, then blocks of short prompts that were
never reused (oldest idle first); then the remaining prompt blocks by a key
that adds credit for past hits to the time they turned idle.
Admission: later turns of a session first, then shortest prompt first, with
aging."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

SHORT = 32        # blocks: prompts under 512 tokens are never reused
AGING = 8.0       # tokens of priority per ms waited
HIT_BONUS = 60000.0  # ms of recency credit per past hit
MAX_HITS = 4


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}
        self.idle_short = {}
        self.heap = []
        self.live = {}  # id -> stamp of its live heap entry
        self.seq = 0
        self.maxdepth = {}  # request -> deepest prompt block cached
        self.first_req = {}  # session -> its first request
        self.c = Counter()
        self.evicted = {}
        self.mist = Counter()

    # ---- cache ----
    def on_cached(self, block, now):
        e = self.evicted.pop(block.hash, None)
        if e is not None:
            h, d = e
            self.c["recomp"] += 1
            self.mist["h%d" % min(h, 3)] += 1
            self.mist["d%d" % (0 if d < 64 else 1 if d < 256 else 2 if d < 512 else 3)] += 1
        if not block.is_output and block.depth > self.maxdepth.get(block.request, -1):
            self.maxdepth[block.request] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif block.hits == 0 and self.maxdepth.get(block.request, 0) < SHORT:
            self.idle_short[block.id] = None
        else:
            self.seq += 1
            self.live[block.id] = block.stamp
            key = now + HIT_BONUS * min(block.hits, MAX_HITS)
            heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def _drop(self, bid):
        self.idle_out.pop(bid, None)
        self.idle_short.pop(bid, None)
        self.live.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self.c["evict"] += 1
        if not block.is_output:
            self.evicted[block.hash] = (block.hits, block.depth)
        self._drop(block.id)

    def select_victims(self, n, now):
        out = []
        for d in (self.idle_out, self.idle_short):
            for bid in d:
                if len(out) >= n:
                    return out
                out.append(bid)
        heap, live = self.heap, self.live
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        first = self.first_req

        def key(i):
            w = waiting[i]
            s = w.session
            if s is not None and first.setdefault(s, w.request) != w.request:
                cost = 0  # a later turn: its history is likely cached
            else:
                cost = w.prompt_tokens
            return (not w.preempted, cost - AGING * (now - w.first_seen))
        return sorted(range(len(waiting)), key=key)

    def stats(self):
        return {"c": dict(self.c), "mist": dict(self.mist)}
