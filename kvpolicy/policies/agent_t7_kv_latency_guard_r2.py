"""Evict the idle block least likely to be reused soon.

Nearly every evicted prompt block is needed again, but the cache turns over
faster than sessions come back, so what matters is which sessions' blocks we
keep. Inter-turn gaps barely correlate within a session but depend on the
turn number and the prompt length, so sessions are put in (turn, length)
classes and a log-binned histogram of gaps is learned per class (a session
silent for GAP_CAP counts as never returning).

Idle blocks sit in one LRU queue per class. To evict, look at the oldest
block of each class and compute P(gap < age + H | gap > age), with H the
age at which blocks are currently being evicted; evict from the class where
it is smallest. Within a class this is LRU, so a request's tail goes before
its head. Output blocks are never reused and go first.
"""
from collections import OrderedDict

from kvpolicy.api import Policy as Base

GAP_CAP = 300000.0     # ms; silent this long -> counted as never returning
NBINS = 10             # bin b holds gaps in [1s*2^(b-1), 1s*2^b), bin 0 < 1s
PRIOR_N = 20.0         # weight of the turn-class (then global) histogram
REFRESH = 10000.0      # ms between histogram rebuilds
EPS = 0.02
HORIZON = 300000.0     # ms
TURN_CLASSES = (1, 2, 3, 4, 6, 9, 14, 20)
LEN_CLASSES = (32, 64, 128, 256)  # prompt length of the last request, blocks
NT = len(TURN_CLASSES) + 1
NL = len(LEN_CLASSES) + 1
NC = NT * NL
LO = [0.0] + [1000.0 * 2 ** (b - 1) for b in range(1, NBINS)]
HI = [1000.0 * 2 ** b for b in range(NBINS)]
HI[-1] = GAP_CAP


def turn_class(t):
    for i, c in enumerate(TURN_CLASSES):
        if t <= c:
            return i
    return NT - 1


def len_class(d):
    for i, c in enumerate(LEN_CLASSES):
        if d < c:
            return i
    return NL - 1


def gap_bin(g):
    b = 0
    while g >= 1000.0 and b < NBINS - 1:
        g /= 2
        b += 1
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.queues = [OrderedDict() for _ in range(NC + 1)]  # last: outputs
        self.where = {}   # block id -> queue index
        self.sess = {}    # session -> [current request, turns, last idle, depth]
        self.pending = {}  # session -> class index, waiting for its next turn
        self.hist = [[0.0] * (NBINS + 1) for _ in range(NC)]  # last: never
        self.probs = None
        self.built_at = -1e18
        self.horizon = HORIZON
        self.picks = [0] * (NC + 1)

    # ---- learning gaps -------------------------------------------------
    def on_cached(self, block, now):
        sid = block.session
        if sid is None:
            return
        s = self.sess.get(sid)
        if s is None:
            self.sess[sid] = [block.request, 1, None, block.depth]
        elif s[0] != block.request:
            c = self.pending.pop(sid, None)
            if c is not None and s[2] is not None:
                self.hist[c][gap_bin(min(now - s[2], GAP_CAP - 1))] += 1
            s[0] = block.request
            s[1] += 1
            s[2] = None
            s[3] = block.depth
        elif block.depth > s[3]:
            s[3] = block.depth

    def build(self, now):
        for sid in [k for k in self.pending if now - self.sess[k][2] > GAP_CAP]:
            self.hist[self.pending.pop(sid)][NBINS] += 1
        nb = NBINS + 1
        glob = [sum(h[b] for h in self.hist) for b in range(nb)]
        gt = sum(glob)
        glob = [x / gt for x in glob] if gt else [1.0 / nb] * nb
        probs = []
        for t in range(NT):
            rows = self.hist[t * NL:(t + 1) * NL]
            th = [sum(r[b] for r in rows) for b in range(nb)]
            tn = sum(th)
            th = [(th[b] + PRIOR_N * glob[b]) / (tn + PRIOR_N) for b in range(nb)]
            for r in rows:
                rn = sum(r)
                probs.append([(r[b] + PRIOR_N * th[b]) / (rn + PRIOR_N) for b in range(nb)])
        self.probs = probs

    def score(self, c, age):
        """P(return within horizon | not returned after `age`)."""
        p = self.probs[c]
        end = age + self.horizon
        before = within = 0.0
        for b in range(NBINS):
            lo, hi = LO[b], HI[b]
            if hi <= age:
                before += p[b]
                continue
            if lo >= end:
                break
            w = hi - lo
            if lo < age:
                f = (age - lo) / w
                before += p[b] * f
                lo = age
            within += p[b] * (min(hi, end) - lo) / w
        return within / (1.0 - before + EPS)

    # ---- cache events --------------------------------------------------
    def on_idle(self, block, now):
        if block.is_output:
            q = NC
        else:
            s = self.sess.get(block.session) if block.session is not None else None
            if s is None:
                q = (NT - 1) * NL + len_class(block.depth)
            else:
                q = turn_class(s[1]) * NL + len_class(s[3])
                if s[0] == block.request:
                    s[2] = now
                    self.pending[block.session] = q
        self.queues[q][block.id] = now
        self.where[block.id] = q

    def _drop(self, bid):
        q = self.where.pop(bid, None)
        if q is not None:
            self.queues[q].pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        if self.probs is None or now - self.built_at > REFRESH:
            self.build(now)
            self.built_at = now
        victims = []
        out = self.queues[NC]
        while out and len(victims) < n:
            bid, _ = out.popitem(last=False)
            del self.where[bid]
            victims.append(bid)
        queues = self.queues
        while len(victims) < n:
            best, bc, bage = 1e9, -1, 0.0
            for c in range(NC):
                q = queues[c]
                if q:
                    age = now - next(iter(q.values()))
                    r = self.score(c, age)
                    if r < best:
                        best, bc, bage = r, c, age
            if bc < 0:
                break
            q = queues[bc]
            k = min(n - len(victims), 16)
            self.picks[bc] += k
            while q and k > 0:
                bid, _ = q.popitem(last=False)
                del self.where[bid]
                victims.append(bid)
                k -= 1
        return victims

    def stats(self):
        return {
            "horizon_ms": round(self.horizon),
            "picks": self.picks,
            "hist": [[int(x) for x in h] for h in self.hist],
        }
