"""Output blocks first, then LRU with a time credit for sessions that recur.

Generated-token blocks are never reused, so they go first. A prompt block's
key is the time it turned idle plus a credit if its session has made at least
two requests: about half the sessions never send a second request, while
those that do tend to run for dozens of turns. The credit shrinks for sessions
whose requests come far apart. Within a request, deeper blocks go first so the
reusable prefix survives.

When a session sends a new request, its idle prompt blocks that the request
did not reuse are probably off its current context; they go right after the
output blocks.
"""
import heapq
import math

from kvpolicy.api import Policy as Base

CREDIT_MS = 40000.0
GAP_POW = 2.0
GAP_REF_MS = 20000.0  # sessions whose typical gap exceeds this get less credit
STALE = -1e17
DEMOTE = True


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.credit = params.get("credit_ms", CREDIT_MS)
        self.heap = []
        self.idle = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> number of requests seen
        self.sess_idle = {}  # session -> last time one of its blocks turned idle
        self.sess_lg = {}    # session -> (sum of log gaps, count)
        self.sess_blocks = {}  # session -> {id: block} idle prompt blocks
        self.req_seen = set()
        self.sess_type = {}   # session -> depth of the first block its first request computed
        self.type_multi = {}  # type -> sessions that made a second request
        self.type_total = {}  # type -> sessions
        self.demoted = set()
        self.n_demoted = 0
        self.demoted_hit = 0

    def on_cached(self, block, now):
        r = block.request
        if r in self.req_seen:
            return
        self.req_seen.add(r)
        s = block.session
        if s is None:
            return
        self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
        t = self.sess_idle.get(s)
        if t is not None:
            a, c = self.sess_lg.get(s, (0.0, 0))
            self.sess_lg[s] = (a + math.log(max(1.0, now - t)), c + 1)
        else:
            self.sess_type[s] = block.depth
            self.type_total[block.depth] = self.type_total.get(block.depth, 0) + 1
        if self.sess_reqs[s] == 2:
            ty = self.sess_type.get(s)
            self.type_multi[ty] = self.type_multi.get(ty, 0) + 1
        blocks = self.sess_blocks.get(s)
        if blocks and DEMOTE:
            for b in blocks.values():
                if self.idle.get(b.id) == b.stamp and b.id not in self.demoted:
                    self.demoted.add(b.id)
                    self.n_demoted += 1
                    self.seq += 1
                    heapq.heappush(self.heap, (STALE - b.depth, self.seq, b.id, b.stamp))

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now - block.depth * 1e-3
        s = block.session
        nreq = self.sess_reqs.get(s, 0) if s is not None else 0
        if nreq >= 2:
            a, c = self.sess_lg.get(s, (0.0, 0))
            f = 1.0
            if c:
                f = min(1.0, GAP_REF_MS / math.exp(a / c)) ** GAP_POW
            k += self.credit * f
        return k

    def on_idle(self, block, now):
        s = block.session
        if s is not None:
            self.sess_idle[s] = now
            if not block.is_output:
                self.sess_blocks.setdefault(s, {})[block.id] = block
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def _forget(self, block):
        self.idle.pop(block.id, None)
        blocks = self.sess_blocks.get(block.session)
        if blocks is not None:
            blocks.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        if block.id in self.demoted:
            self.demoted.discard(block.id)
            self.demoted_hit += 1
        self._forget(block)

    def on_evicted(self, block, now):
        self.demoted.discard(block.id)
        self._forget(block)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        if len(heap) > 4 * len(idle) + 1024:
            heap[:] = [e for e in heap if idle.get(e[2]) == e[3]]
            heapq.heapify(heap)
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        tot = {}
        for ty in self.sess_type.values():
            tot[ty] = tot.get(ty, 0) + 1
        top = sorted(tot.items(), key=lambda kv: -kv[1])[:25]
        return {
            "types": ["%s:%d/%d" % (ty, self.type_multi.get(ty, 0), n) for ty, n in top],
            "n_types": len(tot),
            "sessions": len(self.sess_reqs),
            "heap": len(self.heap),
            "demoted": self.n_demoted,
            "demoted_then_hit": self.demoted_hit,
        }
