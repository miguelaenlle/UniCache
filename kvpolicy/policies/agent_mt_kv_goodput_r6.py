"""Segmented LRU with reuse history and per-app session statistics.

Reuse is very skewed: a prompt block that has been hit once tends to be hit
again and again (shared prefixes), while most never-hit blocks are never
reused. Tiers, evicted in this order (LRU within each):
  output blocks (never reused);
  junk: never-hit blocks of apps whose sessions rarely send a follow-up;
  medium-tier overflow (beyond MID_FRAC of the cache) or stale (MID_MS);
  never-hit prompt blocks;
  medium: blocks of sessions that already sent a follow-up, and blocks
    recomputed after an earlier eviction (their hash is in the ghost table);
  protected: blocks that were hit, or whose hash was hit before eviction.
A session's "app" is the depth of the first block its first request had to
compute, i.e. the length of the shared system prefix it reused; apps are told
apart by that, and their follow-up rate is learned online.
"""
from collections import Counter

from kvpolicy.api import Policy as Base

MID_MS = 900_000
MID_FRAC = 0.7
GHOST_MAX = 600_000
JUNK_MIN_SESS = 50
JUNK_RATE = 0.05


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}    # insertion-ordered: oldest idle first
        self.junk = {}   # never-hit blocks of apps whose sessions rarely return
        self.prob = {}   # never-hit prompt blocks
        self.mid = {}    # id -> idle_since
        self.prot = {}   # reused prompt blocks
        self.mid_cap = int(capacity_blocks * MID_FRAC)
        self.reqs = {}   # session -> first request seen, or True once it returned
        self.app = {}    # session -> depth of its first computed prompt block
        self.app_stats = {}  # app -> [sessions, sessions that returned]
        self.ghost = {}  # evicted hash -> hits at eviction (insertion-ordered)
        self.c = Counter()

    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        r = self.reqs.get(s)
        if r is None:
            self.reqs[s] = block.request
            a = self.app[s] = block.depth
            st = self.app_stats.get(a)
            if st is None:
                st = self.app_stats[a] = [0, 0]
            st[0] += 1
        elif r is not True and r != block.request:
            self.reqs[s] = True
            self.app_stats[self.app[s]][1] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        g = self.ghost.get(block.hash)
        s = block.session
        if block.hits > 0 or (g is not None and g > 0):
            self.prot[block.id] = None
        elif g is not None or (s is not None and self.reqs.get(s) is True):
            self.mid[block.id] = now
        elif self._low_value(s):
            self.junk[block.id] = None
        else:
            self.prob[block.id] = None

    def _low_value(self, s):
        if s is None:
            return False
        st = self.app_stats.get(self.app.get(s))
        return st is not None and st[0] >= JUNK_MIN_SESS and st[1] < JUNK_RATE * st[0]

    def on_hit(self, block, now, was_idle):
        if was_idle:
            k = block.id
            self.c["hit_prot" if k in self.prot else "hit_mid" if k in self.mid
                   else "hit_prob" if k in self.prob else "hit_junk" if k in self.junk
                   else "hit_out"] += 1
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)
        if not block.is_output:
            ghost = self.ghost
            ghost.pop(block.hash, None)
            ghost[block.hash] = block.hits
            if len(ghost) > GHOST_MAX:
                del ghost[next(iter(ghost))]

    def _drop(self, k):
        self.out.pop(k, None)
        self.junk.pop(k, None)
        self.prob.pop(k, None)
        self.mid.pop(k, None)
        self.prot.pop(k, None)

    def select_victims(self, n, now):
        v = []
        for d in (self.out, self.junk):
            for k in d:
                if len(v) >= n:
                    return v
                v.append(k)
        over = len(self.mid) - self.mid_cap
        cutoff = now - MID_MS
        for k, t in self.mid.items():
            if len(v) >= n or (over <= 0 and t > cutoff):
                break
            v.append(k)
            over -= 1
        for k in self.prob:
            if len(v) >= n:
                return v
            v.append(k)
        chosen = set(v)
        for k in self.mid:
            if len(v) >= n:
                return v
            if k not in chosen:
                v.append(k)
        for k in self.prot:
            if len(v) >= n:
                return v
            v.append(k)
        return v

    def stats(self):
        s = dict(self.c)
        s.update(n_prot=len(self.prot), n_prob=len(self.prob), n_mid=len(self.mid),
                 n_junk=len(self.junk), apps={str(a): st for a, st in self.app_stats.items()
                                              if st[0] >= JUNK_MIN_SESS})
        return s
