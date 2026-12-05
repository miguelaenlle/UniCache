"""Segmented LRU tuned for this workload.

Eviction order:
  1. generated-token blocks (never reused here)
  2. kept sessions that have waited longer than KEEP_TTL, oldest first
  3. kept sessions beyond KEEP_CAP blocks, newest session first
  4. prompt blocks never reused (`prob`), oldest idle first: most get no
     reuse after a few seconds
  5. remaining kept sessions, oldest first
  6. prompt blocks reused at least once (`prot`): shared prefixes, LRU

The keep segment holds never-reused prompt blocks of sessions already past
turn 1. Those come back, often many minutes later, far more often than new
sessions do, but there is room for only a few of them, so the policy keeps
the sessions it already holds rather than churning through all of them.
Within a session, blocks leave tail first so the head stays useful.
"""
from collections import Counter

from kvpolicy.api import Policy as Base

KEEP_CAP = 5000
KEEP_TTL = 1200_000  # ms


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.keep_cap = params.get("keep_cap", KEEP_CAP)
        self.keep_ttl = params.get("keep_ttl", KEEP_TTL)
        self.out = {}
        self.prob = {}
        self.prot = {}
        self.keep = {}          # session -> {block id: None}, oldest session first
        self.keep_t = {}        # session -> time it entered keep
        self.keep_n = 0
        self.where = {}         # block id -> session, for kept blocks
        self.sess_req = {}      # session -> latest request
        self.sess_n = Counter() # session -> requests seen
        self.c = Counter()

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_n[s] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        elif block.hits:
            self.prot[block.id] = None
        elif block.session is not None and self.sess_n[block.session] >= 2:
            s = block.session
            if s not in self.keep:
                self.keep[s] = {}
                self.keep_t[s] = now
            self.keep[s][block.id] = None
            self.where[block.id] = s
            self.keep_n += 1
        else:
            self.prob[block.id] = None

    def _drop(self, bid):
        s = self.where.pop(bid, None)
        if s is not None:
            blocks = self.keep[s]
            del blocks[bid]
            self.keep_n -= 1
            if not blocks:
                del self.keep[s]
                del self.keep_t[s]
            return
        for seg in (self.prob, self.prot, self.out):
            if seg.pop(bid, 0) is None:
                return

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self._drop(block.id)
        if block.hits == 1 and block.id in self.where:
            self.c["hit_keep"] += 1

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims = []
        chosen = set()

        def take(blocks, limit):
            for bid in blocks:
                if len(victims) >= limit:
                    return
                if bid not in chosen:
                    chosen.add(bid)
                    victims.append(bid)

        take(self.out, n)
        # expired sessions
        for s in self.keep:
            if len(victims) >= n or now - self.keep_t[s] < self.keep_ttl:
                break
            take(self.keep[s], n)
        # over cap: newest sessions first
        over = self.keep_n - self.keep_cap
        if over > 0 and len(victims) < n:
            limit = min(n, len(victims) + over)
            for s in reversed(self.keep):
                if len(victims) >= limit:
                    break
                take(self.keep[s], limit)
        take(self.prob, n)
        for s in self.keep:
            if len(victims) >= n:
                break
            take(self.keep[s], n)
        take(self.prot, n)
        return victims

    def stats(self):
        d = dict(self.c)
        d["keep_sessions_end"] = len(self.keep)
        return d
