"""Class-weighted, size-aware LRU.

Victims are ranked by an effective idle age; the largest goes first.
  generated-token blocks   always first (never reused)
  single-request sessions  age * SINGLE_W (a follow-up is unlikely)
  shared prefixes          age (blocks of single-request sessions already reused)
  multi-turn sessions      age + MS_PER_BLOCK * session length in blocks
The size term makes long conversations give way before short ones: per block
kept, a short session gets more of its requests under the latency target.
"""
import heapq
from collections import Counter, defaultdict, deque

from kvpolicy.api import Policy as Base

SINGLE_W = 5.0
SHARED_W = 0.3
STALE_MS = 60000.0
GAP_W = 0.5
MS_PER_BLOCK = 40.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}        # id -> idle_since, oldest first
        self.single = {}
        self.shared = {}
        self.mheap = []      # (key, seq, id, stamp); smallest key goes first
        self.midle = {}      # id -> stamp of its live heap entry
        self.seq = 0
        self.where = {}      # id -> the dict holding it (out, single, shared)
        self.sess_req = {}
        self.sess_n = Counter()
        self.sess_len = Counter()  # session -> deepest prompt block seen
        self.sess_gap = {}         # session -> last gap between turns, ms
        self.sess_last = {}       # multi-turn session -> last idle time, oldest first
        self.sess_blocks = defaultdict(deque)  # session -> ids turned idle since its last request
        self.c = Counter()

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_n[s] += 1
            # its blocks still idle stay in the heap; the stale list restarts
            self.sess_blocks[s] = deque()
            t = self.sess_last.pop(s, None)
            if t is not None:
                self.sess_gap[s] = now - t
        if not block.is_output and block.depth >= self.sess_len[s]:
            self.sess_len[s] = block.depth + 1

    def on_idle(self, block, now):
        s = block.session
        if block.is_output:
            q = self.out
        elif s is None or self.sess_n[s] <= 1:
            q = self.shared if block.hits else self.single
        else:
            self.seq += 1
            self.midle[block.id] = block.stamp
            self.sess_last.pop(s, None)
            self.sess_last[s] = now  # moves s to the end: newest last
            self.sess_blocks[s].append(block.id)
            key = (now - MS_PER_BLOCK * self.sess_len[s]
                   - GAP_W * self.sess_gap.get(s, 0.0))
            heapq.heappush(self.mheap, (key, self.seq, block.id, block.stamp))
            return
        q[block.id] = now
        self.where[block.id] = q

    def _drop(self, bid):
        q = self.where.pop(bid, None)
        if q is not None:
            del q[bid]
        else:
            self.midle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def _mhead(self):
        heap, midle = self.mheap, self.midle
        while heap:
            _, _, bid, stamp = heap[0]
            if midle.get(bid) == stamp:
                return heap[0]
            heapq.heappop(heap)
        return None

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) == n:
                return victims
            victims.append(bid)
        self.c["out"] += len(victims)
        # multi-turn sessions quiet for longer than STALE_MS have most likely ended
        midle, last = self.midle, self.sess_last
        while last and len(victims) < n:
            s = next(iter(last))
            if now - last[s] <= STALE_MS:
                break
            ids = self.sess_blocks[s]
            while ids and len(victims) < n:
                bid = ids.popleft()  # deepest first: they turned idle tail to head
                if bid in midle:
                    del midle[bid]
                    victims.append(bid)
                    self.c["stale"] += 1
            if not ids:
                del last[s]
        si, sh = iter(self.single.items()), iter(self.shared.items())
        hs, hh = next(si, None), next(sh, None)
        while len(victims) < n:
            m = self._mhead()
            best, k = -1e18, -1
            if hs is not None:
                best, k = (now - hs[1]) * SINGLE_W, 0
            if hh is not None and (now - hh[1]) * SHARED_W > best:
                best, k = (now - hh[1]) * SHARED_W, 1
            if m is not None and now - m[0] > best:
                k = 2
            if k == 0:
                victims.append(hs[0])
                hs = next(si, None)
            elif k == 1:
                victims.append(hh[0])
                hh = next(sh, None)
            elif k == 2:
                heapq.heappop(self.mheap)
                del self.midle[m[2]]
                victims.append(m[2])
            else:
                break
            self.c[k] += 1
        return victims

    def stats(self):
        return {"evicted_by_class": dict(self.c)}
