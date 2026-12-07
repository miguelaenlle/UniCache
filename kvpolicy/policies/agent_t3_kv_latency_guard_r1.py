"""Output blocks first. Prompt blocks are kept in one FIFO per class and the
victim is the class head least likely to be reused within the next W seconds,
given its class and how long it has been idle.

Class = (session already multi-turn, times the prefix was reused by another
session). The reuse-age distribution of each class is learned online: a hit
ends an idle period at a known age, and an evicted block is remembered by hash
for a while so that a later recompute counts as the reuse it would have been.
W tracks how long blocks currently survive once idle."""
import math
from collections import OrderedDict, deque

from kvpolicy.api import Policy as Base

NBINS = 26
GHOST_MS = 1200000.0


def age_bin(ms):
    if ms <= 0:
        return 0
    b = int(2.0 * math.log2(1.0 + ms / 1000.0))
    return b if b < NBINS - 1 else NBINS - 1


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = OrderedDict()        # idle output blocks, oldest first
        self.fifo = {}                  # class -> OrderedDict(id -> idle_since)
        self.cls = {}                   # id -> class of its current idle period
        self.req_seen = set()
        self.sess_nreq = {}
        self.pending = []
        self.cross = {}                 # prefix hash -> reuses by another session
        self.ghost = {}                 # hash -> (class, idle_since)
        self.ghost_q = deque()          # (evicted_at, hash)
        self.n = {}                     # class -> idle periods started
        self.hist = {}                  # class -> reuse counts by age bin
        self.window = params.get("window", 100000.0)   # W, ms
        self.n_ghost_hits = 0
        self.chain = {}                 # request -> {depth: id} of its prompt blocks
        self.dead = set()               # ids whose prefix has been evicted
        self.n_dead = 0

    def classify(self, block):
        s = block.session
        multi = 0
        if s is not None:
            k = self.sess_nreq.get(s, 0)
            multi = 0 if k < 2 else (1 if k == 2 else 2)
        c = self.cross.get(block.hash, 0)
        return (multi, c if c < 3 else 3)

    def record(self, c, age):
        h = self.hist.get(c)
        if h is None:
            h = self.hist[c] = [0] * NBINS
        h[age_bin(age)] += 1

    # --- events -----------------------------------------------------------
    def on_cached(self, block, now):
        if not block.is_output:
            ch = self.chain.get(block.request)
            if ch is None:
                ch = self.chain[block.request] = {}
            ch[block.depth] = block.id
        g = self.ghost.pop(block.hash, None)
        if g is not None:
            self.record(g[0], now - g[1])
            self.n_ghost_hits += 1
        r = block.request
        if r in self.req_seen:
            return
        self.req_seen.add(r)
        s = block.session
        if s is not None:
            self.sess_nreq[s] = self.sess_nreq.get(s, 0) + 1
        cross = self.cross
        for h, bs in self.pending:
            if bs is None or bs != s:
                cross[h] = cross.get(h, 0) + 1
        self.pending = []

    def on_idle(self, block, now):
        if block.is_output or block.id in self.dead:
            self.out[block.id] = None
            return
        c = self.classify(block)
        self.cls[block.id] = c
        self.n[c] = self.n.get(c, 0) + 1
        q = self.fifo.get(c)
        if q is None:
            q = self.fifo[c] = OrderedDict()
        q[block.id] = now

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        c = self.cls.pop(block.id, None)
        if c is not None:
            self.fifo[c].pop(block.id, None)
            if was_idle and block.idle_since is not None:
                self.record(c, now - block.idle_since)
        if not block.is_output:
            self.pending.append((block.hash, block.session))

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        c = self.cls.pop(block.id, None)
        if c is not None:
            self.fifo[c].pop(block.id, None)
        if block.is_output:
            return
        self.dead.discard(block.id)
        ch = self.chain.get(block.request)
        if ch is not None:
            ch.pop(block.depth, None)
            d = block.depth + 1
            while d in ch:
                bid = ch[d]
                if bid not in self.dead:
                    self.dead.add(bid)
                    self.n_dead += 1
                    dc = self.cls.pop(bid, None)
                    if dc is not None:
                        self.fifo[dc].pop(bid, None)
                        self.out[bid] = None
                d += 1
            if not ch:
                del self.chain[block.request]
        if block.idle_since is None:
            return
        if c is None:
            c = self.classify(block)
        self.ghost[block.hash] = (c, block.idle_since)
        self.ghost_q.append((now, block.hash))
        gq, ghost = self.ghost_q, self.ghost
        while gq and now - gq[0][0] > GHOST_MS:
            _, h = gq.popleft()
            e = ghost.get(h)
            if e is not None and now - e[1] > GHOST_MS:
                del ghost[h]

    # --- choice -----------------------------------------------------------
    def score(self, c, age):
        """P(reuse within the next W | class c, idle for `age`)."""
        h = self.hist.get(c)
        n = self.n.get(c, 0)
        if h is None or n == 0:
            return 0.5
        b0 = age_bin(age)
        b1 = age_bin(age + self.window)
        before = 0
        for i in range(b0):
            before += h[i]
        ahead = 0
        for i in range(b0, b1 + 1):
            ahead += h[i]
        return (ahead + 0.5) / (n - before + 1.0)

    def select_victims(self, n, now):
        victims = []
        out = self.out
        while out and len(victims) < n:
            bid, _ = out.popitem(last=False)
            victims.append(bid)
        if len(victims) >= n:
            return victims
        heads = {}
        for c, q in self.fifo.items():
            if q:
                bid = next(iter(q))
                heads[c] = self.score(c, now - q[bid])
        while heads and len(victims) < n:
            c = min(heads, key=heads.get)
            q = self.fifo[c]
            bid, _ = q.popitem(last=False)
            del self.cls[bid]
            victims.append(bid)
            if q:
                heads[c] = self.score(c, now - q[next(iter(q))])
            else:
                del heads[c]
        return victims

    def stats(self):
        return {"window_ms": round(self.window), "ghost_hits": self.n_ghost_hits,
                "ghost_size": len(self.ghost),
                "dead_moved": self.n_dead,
                "classes": {"%d%d" % c: [self.n.get(c, 0), sum(h)]
                            for c, h in sorted(self.hist.items())}}
