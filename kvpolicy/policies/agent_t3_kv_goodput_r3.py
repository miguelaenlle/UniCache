"""Output blocks first; prompt blocks by idle time plus a learned reuse bonus.

Each idle prompt block falls in a class, and the policy learns online how often
an idle block of that class is used again (hit while idle, or recomputed after
we evicted it). A block's key is the time it turned idle plus a bonus
proportional to its class's reuse rate; the smallest key is evicted first.

The class is the session's template while the session is on its first turn
(the deepest shared block its first request reused, which in practice names
the app or system prompt: return and sharing rates differ widely between
them), or the session's turn count after that, plus a coarse depth bucket.
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

REUSE_BONUS_MS = 120000.0
SIZE_REF = 32     # blocks; longer prompts get a smaller bonus per block
SIZE_EXP = 0.0
PRIOR_GAP_MS = 40000.0
GAP_MULT = 2.0
MIN_HOLD_MS = 30000.0
MAX_HOLD_MS = 200000.0
WINDOW_MS = 120000.0  # reuse later than this after going idle earns no credit
PRIOR_RATE = 0.2
PRIOR_WEIGHT = 2.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, never reused
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess = {}  # session -> [last request, turns, template]
        self.cls = {}   # block id -> class it was ranked under when it went idle
        self.gone = {}  # hash of an evicted prompt block -> its class
        self.succ = Counter()
        self.tot = Counter()
        self.gsum = Counter()  # summed idle-to-reuse gaps of the successes
        self.last_idle = (None, None, 0.0, 0)
        self.hit_now = None   # time of the latest hit
        self.hit_deep = None  # (depth, hash) of the deepest block hit then

    def klass(self, block):
        st = self.sess.get(block.session)
        if st is None:
            head = None
        elif st[1] == 1:
            head = st[2]
        else:
            head = min(st[1], 4)
        return (head, min(block.depth >> 5, 3))

    def rate(self, c):
        return (self.succ[c] + PRIOR_RATE * PRIOR_WEIGHT) / (self.tot[c] + PRIOR_WEIGHT)

    def bonus(self, c):
        """How much longer than plain LRU to keep a block of class c: its
        reuse rate times a multiple of its typical wait before reuse."""
        s = self.succ[c]
        gap = (self.gsum[c] + PRIOR_GAP_MS * 2) / (s + 2)
        hold = min(max(GAP_MULT * gap, MIN_HOLD_MS), MAX_HOLD_MS)
        return self.rate(c) * hold

    def on_cached(self, block, now):
        if block.is_output:
            return
        g = self.gone.pop(block.hash, None)
        if g is not None and now - g[1] < WINDOW_MS:
            self.succ[g[0]] += 1  # we evicted it and it was needed again soon
            self.gsum[g[0]] += now - g[1]
        s = block.session
        st = self.sess.get(s)
        if st is None:
            if self.hit_now == now and self.hit_deep is not None:
                t = (block.depth, self.hit_deep[1])
            else:
                t = (block.depth, None)
            self.sess[s] = [block.request, 1, t]
        elif st[0] != block.request:
            st[0] = block.request
            st[1] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        c = self.klass(block)
        self.cls[block.id] = c
        self.seq += 1
        self.idle[block.id] = block.stamp
        # A request's blocks go idle tail first; never rank a block below the
        # deeper one before it, or eviction would strand the tail.
        last = self.last_idle
        if last[0] == now and last[1] == block.session:
            size = last[3]
        else:
            size = block.depth + 1
        key = now + self.bonus(c) * (SIZE_REF / max(size, SIZE_REF)) ** SIZE_EXP
        if last[0] == now and last[1] == block.session and last[2] > key:
            key = last[2]
        self.last_idle = (now, block.session, key, size)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        c = self.cls.pop(block.id, None)
        if c is not None and was_idle:
            gap = now - block.idle_since
            if gap < WINDOW_MS:
                self.succ[c] += 1
                self.gsum[c] += gap
            self.tot[c] += 1
        if self.hit_now != now:
            self.hit_now = now
            self.hit_deep = None
        if self.hit_deep is None or block.depth > self.hit_deep[0]:
            self.hit_deep = (block.depth, block.hash)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        c = self.cls.pop(block.id, None)
        if c is not None:
            self.tot[c] += 1
            self.gone[block.hash] = (c, block.idle_since)

    def select_victims(self, n, now):
        victims, out = [], self.out
        while out and len(victims) < n:
            bid = next(iter(out))
            del out[bid]
            victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        out = {"classes": len(self.tot)}
        for i, (c, n) in enumerate(self.tot.most_common(30)):
            h = c[0]
            name = "t%d" % h if isinstance(h, int) else ("d%d" % h[0] if h else "none")
            out["c%02d" % i] = "%s z%d %d/%d" % (name, c[1], self.succ[c], n)
        return out
