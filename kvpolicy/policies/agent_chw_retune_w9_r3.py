"""Joint policy: output blocks first, then LRU with a bonus for reused (shared)
prefix blocks; admission favours requests with less uncached work, with aging."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 5000.0
DEPTH_MS = 20.0  # deeper blocks are less shared: evict them a little sooner
SESS_BONUS_MS = 5000.0
SESS_CAP = 1  # blocks of sessions already seen with several requests   # each past hit keeps a block as if it were this much fresher
HIT_CAP = 8
COLD_PENALTY_MS = 0.0
REUSE_GAP = False
GAP_CAP_MS = 120000.0  # never-hit blocks of a session seen only once
AGE_LIMIT_MS = 1500.0    # waiting longer than this: back to arrival order
SJF = False
HOT_FIRST = False


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}  # session -> (last request id, request count)
        self.sess_depth = {}  # session -> deepest cached prompt block depth seen
        self.n_out = 0
        self.n_hit_idle = 0
        self.hist = [0] * 10

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.n_out += 1
        elif block.session is not None:
            last, cnt = self.sess_reqs.get(block.session, (None, 0))
            if last != block.request:
                self.sess_reqs[block.session] = (block.request, cnt + 1)
            d = self.sess_depth.get(block.session, -1)
            if block.depth > d:
                self.sess_depth[block.session] = block.depth

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18 + now
        else:
            if REUSE_GAP:
                # predicted time to next reuse: mean gap between past uses
                key = now - min((now - block.cached_at) / max(block.hits, 0.5), GAP_CAP_MS)
            else:
                key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP)
            key -= DEPTH_MS * block.depth
            turns = self.sess_reqs.get(block.session, (0, 0))[1] if block.session is not None else 0
            if turns >= 2:
                key += SESS_BONUS_MS * min(turns - 1, SESS_CAP)
            elif block.hits == 0:
                key -= COLD_PENALTY_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.hist[min(block.hits, 9)] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return [0] if waiting else []
        if not SJF and not HOT_FIRST:
            return list(range(len(waiting)))
        if not SJF:
            # follow-up turns first (their prefix is cached and may be evicted while waiting)
            hot, cold = [], []
            for i, w in enumerate(waiting):
                if (w.preempted or now - w.first_seen > AGE_LIMIT_MS
                        or (w.session is not None and w.session in self.sess_depth)):
                    hot.append(i)
                else:
                    cold.append(i)
            return hot + cold
        old, rest = [], []
        bs = self.block_size
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > AGE_LIMIT_MS:
                old.append(i)
            else:
                cached = (self.sess_depth.get(w.session, -1) + 1) * bs if w.session is not None else 0
                rest.append((max(w.prompt_tokens - cached, 0), i))
        rest.sort()
        return old + [i for _, i in rest]

    def stats(self):
        return {"out_blocks": self.n_out, "hit_hist": self.hist,
                "sessions": len(self.sess_depth)}
