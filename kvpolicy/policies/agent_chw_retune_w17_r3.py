"""Class-aware LRU eviction, first come first served admission.

Idle blocks are ranked into classes and evicted lowest class first, least
recently idle first within a class:
  0  generated-token blocks (never reused)
  1  prompt blocks never hit, from a session seen with only one request
  2  everything else (shared prefixes, multi-turn sessions)
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.W = 60000.0  # ms of extra idle life per earlier hit
        self.sess_reqs = {}  # session -> set of request ids (capped)
        self.n = [0, 0, 0]
        self.ev, self.evc, self.rec = {}, {}, {}
        self.q = [0] * 6  # queue len 0,1,2,3+, preempted seen, max running

    def _cls(self, block):
        if block.is_output:
            return 0
        return 2

    # ---- cache ----
    def on_cached(self, block, now):
        c = self.ev.pop(block.hash, None)
        if c is not None:
            self.rec[c] = self.rec.get(c, 0) + 1
        s = block.session
        if s is not None:
            reqs = self.sess_reqs.get(s)
            if reqs is None:
                self.sess_reqs[s] = {block.request}
            elif len(reqs) < 2:
                reqs.add(block.request)

    def on_idle(self, block, now):
        self.seq += 1
        c = self._cls(block)
        self.n[c] += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (c, now + self.W * min(block.hits, 3), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output:
            return
        c = (min(block.hits, 3), min(block.depth // 128, 4),
             len(self.sess_reqs.get(block.session, ())))
        self.ev[block.hash] = c
        self.evc[c] = self.evc.get(c, 0) + 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        q = self.q
        q[min(len(waiting), 3)] += 1
        q[4] += sum(1 for w in waiting if w.preempted)
        q[5] = max(q[5], running)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        known = self.sess_reqs

        def key(i):
            w = waiting[i]
            warm = w.session is not None and w.session in known
            return (not w.preempted, not warm, w.prompt_tokens - w.computed_tokens)
        return sorted(range(len(waiting)), key=key)

    def stats(self):
        return {"idle_by_class": self.n, "queue": self.q,
                "evrec": {str(k): [v, self.rec.get(k, 0)] for k, v in sorted(self.evc.items())}, "sessions": len(self.sess_reqs),
                "multi": sum(1 for r in self.sess_reqs.values() if len(r) > 1)}
