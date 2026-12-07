"""LRU that first drops blocks unlikely to be reused within LRU's window.

Most reuse here happens within a few seconds of a block turning idle (agent
loops sending the next turn right away), and under this load LRU evicts a block
a few seconds after it turns idle. A session whose think time has been long will
not be back before LRU drops its blocks anyway, so evicting them first only
lengthens the window for sessions that come back quickly.

Order: generated-token blocks (never reused); blocks of slow sessions, slowest
first, unless other sessions share them; the rest in LRU order.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

SLOW_GAP_MS = 10000.0  # learned think time above this: session is "slow"
GAP_EMA = 0.5
OVERDUE_K = 3.0          # idle longer than K think times: probably finished
OVERDUE_MIN_MS = 5000.0
SHORT_FIRST = 128        # blocks; shorter first prompts rarely get a follow-up
SHORT_FIRST_DUE_MS = 5000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}      # oldest first
        self.slow = {}     # id -> stamp of the live heap entry
        self.heap = []     # (-think time, seq, id, stamp)
        self.seq = 0
        self.main = {}     # id -> stamp, oldest first
        self.overdue = []  # (due time, -depth, seq, id, stamp) for main blocks
        self.n_overdue = 0
        self.req_seen = set()
        self.sess_nreq = defaultdict(int)
        self.req_len = defaultdict(int)  # request -> prompt blocks seen
        self.sess_end = {}
        self.sess_gap = {}
        self.n_slow = 0
        self.n_shared_kept = 0

    def on_cached(self, block, now):
        r = block.request
        if r not in self.req_seen:
            self.req_seen.add(r)
            s = block.session
            self.sess_nreq[s] += 1
            end = self.sess_end.get(s)
            if end is not None:
                g = max(0.0, now - end)
                old = self.sess_gap.get(s)
                self.sess_gap[s] = g if old is None else GAP_EMA * g + (1 - GAP_EMA) * old
        if not block.is_output and block.depth >= self.req_len[r]:
            self.req_len[r] = block.depth + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        s = block.session
        self.sess_end[s] = now
        g = self.sess_gap.get(s, 0.0)
        if g > SLOW_GAP_MS:
            # more hits than the session's own later turns can explain: shared
            if block.hits > self.sess_nreq[s]:
                self.n_shared_kept += 1
            else:
                self.seq += 1
                self.slow[block.id] = block.stamp
                heapq.heappush(self.heap, (-g, self.seq, block.id, block.stamp))
                self.n_slow += 1
                return
        self.main[block.id] = block.stamp
        due = None
        if s in self.sess_gap:
            due = now + max(OVERDUE_MIN_MS, OVERDUE_K * g)
        elif (block.hits == 0 and self.sess_nreq[s] == 1
              and self.req_len[block.request] < SHORT_FIRST):
            due = now + SHORT_FIRST_DUE_MS
        if due is not None:
            self.seq += 1
            heapq.heappush(self.overdue, (due, -block.depth, self.seq, block.id, block.stamp))

    def _drop(self, bid):
        if bid in self.main:
            del self.main[bid]
        elif bid in self.slow:
            del self.slow[bid]
        else:
            self.out.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        v = []
        for bid in self.out:
            if len(v) >= n:
                return v
            v.append(bid)
        heap, slow = self.heap, self.slow
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if slow.get(bid) == stamp:
                del slow[bid]
                v.append(bid)
        od, main = self.overdue, self.main
        while od and len(v) < n and od[0][0] < now:
            _, _, _, bid, stamp = heapq.heappop(od)
            if main.get(bid) == stamp:
                del main[bid]
                v.append(bid)
                self.n_overdue += 1
        while od and od[0][0] < now and main.get(od[0][3]) != od[0][4]:
            heapq.heappop(od)
        for bid in main:
            if len(v) >= n:
                break
            v.append(bid)
        return v

    def stats(self):
        return {"idle_slow": self.n_slow, "shared_kept_in_main": self.n_shared_kept,
                "overdue_evicted": self.n_overdue}
