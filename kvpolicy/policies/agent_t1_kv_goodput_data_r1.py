"""Session-aware LRU.

Output blocks go first (never reused). Prompt blocks are ranked by the time
they turned idle plus a bonus that grows with the chance their session sends
another request: a session seen once continues ~1/3 of the time, one seen
twice or more ~90%+ of the time. Within a request, blocks turn idle tail to
head, so ties evict the tail first and keep prefixes intact.
"""
import heapq

from kvpolicy.api import Policy as Base

# P(session sends another request | it has sent k so far), from the profile.
P_NEXT = {1: 0.331, 2: 0.897, 3: 0.93, 4: 0.922, 5: 0.922, 6: 0.954,
          7: 0.963, 8: 0.977}
P_DEFAULT = 0.99
BONUS_MS = 80000.0
DEAD = True
NEW_W = 0.0
SZ_W = 50.0         # ms per block of the session's context
SZ_CAP = 300     # ms per new prompt block a session's turn usually adds
NEW_CAP = 300
SHARED_MS = 0.0
GAP0_MS = 25000.0    # prior gap before a session's second request
EMA = 0.3
GAP_W = 0.5
MODE = 0
GAP_CAP_MS = 120000.0  # extra for blocks reused across sessions


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess = {}  # session -> [last request id, request count]
        self.n_out = 0
        self.n_shared = 0
        self.chain = {}  # (session, depth) -> latest prompt block there
        self.dead = []   # (id, stamp) of idle blocks behind an evicted one
        self.dead_ids = set()
        self.n_dead = 0

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if not block.is_output:
            self.chain[(s, block.depth)] = block
        st = self.sess.get(s)
        if st is None:
            self.sess[s] = [block.request, 1, now, GAP0_MS, 0, 0.0, 0]
        elif st[0] != block.request:
            gap = now - st[2]
            st[5] = st[4] if st[1] == 1 else (1 - EMA) * st[5] + EMA * st[4]
            st[4] = 0
            st[0] = block.request
            st[1] += 1
            st[2] = now
            st[3] = gap if st[1] == 2 else (1 - EMA) * st[3] + EMA * gap
        if not block.is_output:
            st = self.sess[s]
            st[4] += 1
            if block.depth > st[6]:
                st[6] = block.depth

    def key(self, block, now):
        if block.is_output:
            self.n_out += 1
            return now - 1e9
        st = self.sess.get(block.session)
        k = st[1] if st else 1
        gap = st[3] if st else GAP0_MS
        p = P_NEXT.get(k, P_DEFAULT)
        if MODE == 1:
            bonus = -GAP_W * min(gap, GAP_CAP_MS) / p
        else:
            bonus = BONUS_MS * p - GAP_W * min(gap, GAP_CAP_MS)
        if st and st[1] > 1:
            bonus -= NEW_W * min(st[5], NEW_CAP)
        if st:
            bonus += SZ_W * min(st[6], SZ_CAP)
        if block.hits > 1:
            self.n_shared += 1
            bonus += SHARED_MS
        return now + bonus

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is None or block.is_output or not DEAD:
            return
        chain, idle = self.chain, self.idle
        d = block.depth
        if chain.get((s, d)) is not block:
            return
        del chain[(s, d)]
        # Blocks after a missing one cannot be reused: queue them first.
        while True:
            d += 1
            b = chain.get((s, d))
            if b is None or b.id in self.dead_ids or idle.get(b.id) != b.stamp:
                break
            self.dead_ids.add(b.id)
            self.dead.append((b.id, b.stamp))

    def select_victims(self, n, now):
        victims, heap, idle, dead = [], self.heap, self.idle, self.dead
        while dead and len(victims) < n:
            bid, stamp = dead.pop()
            self.dead_ids.discard(bid)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.n_dead += 1
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        if len(heap) > 4 * len(idle) + 1000:
            self.heap = [e for e in heap if idle.get(e[2]) == e[3]]
            heapq.heapify(self.heap)
        return victims

    def stats(self):
        return {"sessions": len(self.sess), "idle_out": self.n_out,
                "idle_shared": self.n_shared, "dead_evicted": self.n_dead}
