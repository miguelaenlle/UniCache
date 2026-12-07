"""Tiered eviction.

  tier 0  generated-token blocks (never reused)
  tier 1  never-hit prompt blocks of short prompts (short prompts never hit)
  tier 2  never-hit blocks of long prompts that reused a cached prefix: the
          part after the shared prefix
  tier 3  never-hit blocks of long prompts that reused nothing (may become a
          shared prefix)
  tier 4  prompt blocks that have been reused: GDSF-style, key = clock + hits,
          where clock rises to the key of each evicted block (ageing)

Tiers 0-3 are LRU; each tier is drained before the next.
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

SHORT_BLOCKS = 32  # prompts under 512 tokens
HIT_CAP = 16
UNIFIED = True  # long-prompt blocks share one aged heap instead of tiers 2-3
FRESH_B = 0.5 # head start of a never-hit block from a prompt that hit nothing
HEAD_B = 1.0    # extra head start for shallow blocks (prefix reuse is monotone)
HEAD_D = 64.0  # depth at which that head start halves
AGE_MS = 60000.0  # one unit of head start per this much time; 0 = GDSF clock
HOT_B = 2.0 # head start of a reused block, on top of its hit count
HOT = 4
ORDER = (0, 1, 2, 3, HOT)
GHOSTS = 200000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = [{}, {}, {}, {}]  # insertion-ordered: oldest idle first
        self.where = {}
        self.req_depth = {}  # request -> deepest prompt block cached
        self.req_first = {}  # request -> shallowest prompt block it computed
        self.heap = []
        self.hot = {}  # id -> stamp of live heap entry
        self.clock = 0.0
        self.last_now = 0.0
        self.seq = 0
        self.evict_tier = Counter()
        self.gone = {}  # hash -> tier at eviction
        self.regret = Counter()
        self.regret_gap = Counter()
        self.idle_age = Counter()  # seconds idle at eviction, long-prompt blocks

    def on_cached(self, block, now):
        g = self.gone.pop(block.hash, None)
        if g is not None:
            self.regret[g[0]] += 1
            if g[2]:
                self.regret_gap[g[2]] += 1
        if not block.is_output:
            r = block.request
            if block.depth > self.req_depth.get(r, -1):
                self.req_depth[r] = block.depth
            if block.depth < self.req_first.get(r, 1 << 30):
                self.req_first[r] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            t = 0
        elif block.hits > 0:
            self._push(block, HOT, HOT_B + min(block.hits, HIT_CAP), now)
            return
        elif self.req_depth.get(block.request, 0) < SHORT_BLOCKS:
            t = 1
        elif self.req_first.get(block.request, 0) > 0:
            t = 2
            if UNIFIED:
                self._push(block, t, HEAD_B / (1 + block.depth / HEAD_D), now)
                return
        else:
            t = 3
            if UNIFIED:
                self._push(block, t, FRESH_B + HEAD_B / (1 + block.depth / HEAD_D), now)
                return
        self.tiers[t][block.id] = None
        self.where[block.id] = t

    def _push(self, block, t, bonus, now):
        self.seq += 1
        self.hot[block.id] = block.stamp
        base = now / AGE_MS if AGE_MS else self.clock
        self.last_now = now
        heapq.heappush(self.heap, (base + bonus, -block.depth, self.seq,
                                   block.id, block.stamp))
        self.where[block.id] = t

    def _drop(self, bid):
        t = self.where.pop(bid, None)
        if t is None:
            return None
        self.hot.pop(bid, None)
        if t != HOT:
            self.tiers[t].pop(bid, None)
        return t

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        t = self._drop(block.id)
        if t is not None:
            self.evict_tier[t] += 1
            if t >= 2:
                d = block.depth
                frac = d / (self.req_depth.get(block.request, d) + 1)
                tag = "%d|d%d|f%d" % (t, min(d // 128, 8), int(frac * 4))
                self.idle_age[tag] += 1
                self.gone[block.hash] = (t, now, tag)
            else:
                self.gone[block.hash] = (t, now, None)
            if len(self.gone) > GHOSTS:
                del self.gone[next(iter(self.gone))]

    def select_victims(self, n, now):
        out = []
        for t in ORDER:
            if t == HOT:
                heap, hot = self.heap, self.hot
                while heap and len(out) < n:
                    key, _, _, bid, stamp = heapq.heappop(heap)
                    if hot.get(bid) == stamp:
                        del hot[bid]
                        self.clock = max(self.clock, key)
                        out.append(bid)
            else:
                for bid in self.tiers[t]:
                    out.append(bid)
                    if len(out) >= n:
                        break
            if len(out) >= n:
                break
        return out

    def stats(self):
        return {"evict_tier": dict(sorted(self.evict_tier.items())),
                "regret": dict(sorted(self.regret.items())),
                "regret_by": dict(sorted(self.regret_gap.items())),
                "evict_by": dict(sorted(self.idle_age.items())),
                "clock": self.clock, "last_now": self.last_now}
