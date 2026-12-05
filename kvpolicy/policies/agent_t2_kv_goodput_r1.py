"""Session-aware segmented eviction.

Generated-token blocks go first: follow-up prompts never contain them.

Prompt blocks fall in two segments, decided when the block turns idle:
  protected  blocks of sessions seen for more than one turn, and blocks that
             were reused or recomputed after an eviction (shared prompts)
  probation  everything else: mostly single-turn sessions (most sessions in
             this traffic), which rarely come back
Probation goes first, oldest idle first (a request's tail before its head).
Protected blocks are ranked by idle time plus a bonus that grows with the
session's turn count, and their idle count is capped so that they can never
crowd out the working set: above the cap the protected segment pays.
"""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

MULTI_BONUS = 200_000.0  # ms of extra idle time for sessions with TURN_CAP+ turns
TURN_CAP = 4
PROT_SHARE = 0.95         # max share of the cache held by idle protected blocks


def _bucket(x):
    b = 1
    while b < x:
        b *= 2
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}     # idle output blocks, oldest first
        self.prob = {}    # idle probation blocks, oldest first
        self.heap = []    # protected: (key, seq, id, stamp)
        self.prot = {}    # id -> stamp of live protected entries
        self.seq = 0
        self.quota = int(PROT_SHARE * capacity_blocks)
        self.sess = {}    # session -> [last request, turns]
        self.gone = set()     # hashes evicted while still possibly useful
        self.popular = set()  # ids of blocks recomputed after eviction
        self.n_sel = 0
        self.prot_sum = 0
        self.over_quota = 0
        self.evict_cls = Counter()

    def on_cached(self, block, now):
        if block.hash in self.gone:
            self.gone.discard(block.hash)
            self.popular.add(block.id)
        s = block.session
        if s is None:
            return
        r = self.sess.get(s)
        if r is None:
            self.sess[s] = [block.request, 1]
        elif r[0] != block.request:
            r[0] = block.request
            r[1] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        r = self.sess.get(block.session)
        if r is not None and r[1] > 1:
            bonus = MULTI_BONUS * min(r[1], TURN_CAP) / TURN_CAP
        elif block.hits > 0 or block.id in self.popular:
            bonus = 0.0
        else:
            self.prob[block.id] = None
            return
        self.seq += 1
        self.prot[block.id] = block.stamp
        heapq.heappush(self.heap, (now + bonus, self.seq, block.id, block.stamp))

    def _drop(self, bid):
        self.out.pop(bid, None)
        self.prob.pop(bid, None)
        self.prot.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)
        self.popular.discard(block.id)
        if not block.is_output:
            self.gone.add(block.hash)
        r = self.sess.get(block.session)
        if block.is_output:
            c = "out"
        elif r is not None and r[1] > 1:
            c = "multi"
        else:
            c = "single"
        self.evict_cls[c] += 1

    def _pop_prot(self):
        heap, prot = self.heap, self.prot
        while heap:
            _, _, bid, stamp = heapq.heappop(heap)
            if prot.get(bid) == stamp:
                del prot[bid]
                return bid
        return None

    def select_victims(self, n, now):
        self.n_sel += 1
        self.prot_sum += len(self.prot)
        victims = []
        out, prob = self.out, self.prob
        while len(victims) < n and out:
            bid = next(iter(out))
            del out[bid]
            victims.append(bid)
        while len(victims) < n and len(self.prot) > self.quota:
            self.over_quota += 1
            victims.append(self._pop_prot())
        while len(victims) < n and prob:
            bid = next(iter(prob))
            del prob[bid]
            victims.append(bid)
        while len(victims) < n:
            bid = self._pop_prot()
            if bid is None:
                break
            victims.append(bid)
        if len(self.heap) > 4 * self.capacity_blocks:
            self.heap = [e for e in self.heap if self.prot.get(e[2]) == e[3]]
            heapq.heapify(self.heap)
        return victims

    def stats(self):
        return {"evicted_by_class": dict(self.evict_cls),
                "mean_prot_idle": round(self.prot_sum / max(1, self.n_sel), 1),
                "over_quota_evictions": self.over_quota,
                "selects": self.n_sel}
