"""Eviction: generated-token blocks first (never reused), then idle prompt blocks
ranked by recency plus a bonus for blocks that have been reused (shared prefixes).
Admission: shortest uncomputed prompt first, with aging so nobody waits too long."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0   # each reuse makes a block look this much more recent
HIT_CAP = 4
SESS_BONUS_MS = 60000.0
DEPTH_PEN_MS = 20.0     # per block of depth: deep tails go before shared heads  # blocks of sessions that already had a follow-up
AGE_LIMIT_MS = 1500.0    # past this wait, a request goes ahead in arrival order


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sessions_seen = {}
        self.st = defaultdict(int)
        self.cur = {}
        self.sess_reqs = {}

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_BONUS_MS * min(block.hits, HIT_CAP) - DEPTH_PEN_MS * block.depth
        if block.session is not None and len(self.sess_reqs.get(block.session, ())) >= 2:
            k += SESS_BONUS_MS
        return k

    def on_cached(self, block, now):
        if block.session is not None:
            self.sessions_seen[block.session] = now
            r = self.sess_reqs.get(block.session)
            if r is None:
                self.sess_reqs[block.session] = {block.request}
            elif len(r) < 2:
                r.add(block.request)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        s = self.st
        s["hits"] += 1
        d = block.depth
        s["d" + ("<16" if d < 16 else "<64" if d < 64 else "<256" if d < 256 else "256+")] += 1
        s["h" + str(min(block.hits, 5))] += 1
        if was_idle and block.idle_since is not None:
            a = now - block.idle_since
            s["age" + ("<1s" if a < 1e3 else "<10s" if a < 1e4 else "<60s" if a < 6e4 else "<300s" if a < 3e5 else "300s+")] += 1

    def stats(self):
        return dict(self.st)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.st
        s["ev_out" if block.is_output else "ev_prompt"] += 1
        if not block.is_output:
            s["ev_h" + str(min(block.hits, 3))] += 1
            if block.idle_since is not None:
                a = now - block.idle_since
                s["evage" + ("<10s" if a < 1e4 else "<60s" if a < 6e4 else "<300s" if a < 3e5 else "300s+")] += 1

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
        s = self.st
        if waiting:
            s["o_nonempty"] += 1
            s["o_running_sum"] += running
            s["o_wait_sum"] += len(waiting)
            for w in waiting:
                if w.preempted:
                    s["o_preempted_seen"] += 1
                if w.request not in self.cur:
                    self.cur[w.request] = 1
                    s["req_" + ("sess_seen" if w.session in self.sessions_seen else "new")] += 1
        if len(waiting) < 2:
            return list(range(len(waiting)))
        old, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen >= AGE_LIMIT_MS:
                old.append(i)
            else:
                rest.append(i)
        seen = self.sessions_seen

        def cost(i):
            w = waiting[i]
            c = w.prompt_tokens - w.computed_tokens
            if w.session is not None and w.session in seen:
                c *= 0.2  # earlier turn likely cached
            return c

        rest.sort(key=cost)
        return old + rest
