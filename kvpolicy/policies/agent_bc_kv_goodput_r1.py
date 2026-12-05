"""Segmented eviction over idle blocks, with session gap prediction.

Output blocks are never reused, so they go first, together with orphans: blocks
deeper in a session's chain than a block that was just evicted (prefix reuse
stops at the first missing block, so they cannot be hit any more). Prompt blocks
that have never been hit sit in a probation heap ordered by (idle time - W *
predicted gap until the session's next request): blocks of sessions that come
back quickly stay, blocks of slow or one-shot sessions go. Blocks that have been
reused rank by hit count, then idle time, and leave only when probation is empty.
"""
import heapq
from collections import OrderedDict, defaultdict

from kvpolicy.api import Policy as Base

MAXHITS = 3
W = 1.0
G0 = 300000.0     # predicted gap for a session seen once, ms
GMAX = 600000.0
ORPHANS = True
HIT1 = 3         # blocks with at most this many hits compete in probation
HIT_MS = 400000.0 # probation credit per hit


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = OrderedDict()
        self.pheap = []
        self.heap = []
        self.live = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.n = defaultdict(int)
        self.sess_req = {}
        self.sess_t = {}
        self.sess_gap = {}
        self.sdepth = defaultdict(list)  # session -> max-heap of (-depth, id)
        self.cached = set()
        self.orphan = set()

    def on_cached(self, block, now):
        s = block.session
        if self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            if s in self.sess_t:
                self.sess_gap[s] = now - self.sess_t[s]
            self.sess_t[s] = now
        if not block.is_output:
            self.cached.add(block.id)
            heapq.heappush(self.sdepth[s], (-block.depth, block.id))

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output or bid in self.orphan:
            self.out[bid] = None
            return
        self.seq += 1
        self.live[bid] = block.stamp
        if block.hits > HIT1:
            heapq.heappush(self.heap, (min(block.hits, MAXHITS), self.seq, bid, block.stamp))
        else:
            g = min(self.sess_gap.get(block.session, G0), GMAX)
            heapq.heappush(self.pheap, (now - W * g + HIT_MS * block.hits, self.seq, bid, block.stamp))

    def _drop(self, bid):
        if self.out.pop(bid, 0) is not None:
            self.live.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        if block.id in self.orphan:
            self.n["orphan_hit"] += 1
            self.orphan.discard(block.id)
        if was_idle:
            self._drop(block.id)

    def on_evicted(self, block, now):
        bid = block.id
        self._drop(bid)
        if bid not in self.cached:
            return
        self.cached.discard(bid)
        if bid in self.orphan:
            self.orphan.discard(bid)
            return
        if not ORPHANS:
            return
        h = self.sdepth.get(block.session)
        d = block.depth
        cached, orphan, live, out = self.cached, self.orphan, self.live, self.out
        while h and -h[0][0] > d:
            _, cid = heapq.heappop(h)
            if cid in cached and cid not in orphan:
                orphan.add(cid)
                self.n["orphaned"] += 1
                if live.pop(cid, None) is not None:
                    out[cid] = None
        if not h:
            self.sdepth.pop(block.session, None)

    def select_victims(self, n, now):
        self.n["calls"] += 1
        self.n["idle_sum"] += len(self.live) + len(self.out)
        self.n["n_sum"] += n
        victims = []
        out, live = self.out, self.live
        while len(victims) < n:
            if out:
                victims.append(out.popitem(last=False)[0])
                self.n["out"] += 1
                continue
            heap, k = (self.pheap, "prob") if self.pheap else (self.heap, "prot")
            if not heap:
                break
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                victims.append(bid)
                self.n[k] += 1
        return victims

    def stats(self):
        return dict(self.n)
