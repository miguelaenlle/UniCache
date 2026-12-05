"""Eviction: generated-token blocks first (never reused), then prompt blocks
ranked by LRU with a bonus for blocks that have been reused. Admission: FCFS."""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.st = {}
        self.pre = set()
        self.sess = {}
        self.dpen = params.get("dpen", 20.0)
        self.sbonus = params.get("sbonus", 30000.0)
        self.bonus = params.get("bonus", 25000.0)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + self.bonus * math.log2(1 + block.hits)
        if block.session is not None and len(self.sess.get(block.session, ())) >= 2:
            k += self.sbonus
        return k - self.dpen * block.depth

    def on_cached(self, block, now):
        if block.session is not None:
            s = self.sess.get(block.session)
            if s is None:
                s = self.sess[block.session] = set()
            if len(s) < 2:
                s.add(block.request)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        st = self.st
        if was_idle and block.idle_since is not None:
            gap = now - block.idle_since
            b = 0
            while b < 9 and gap > 1000 * (2 ** b):
                b += 1
            k = ("h0_" if block.hits <= 1 else "hN_") + str(b)
            st[k] = st.get(k, 0) + 1
        st["hits_total"] = st.get("hits_total", 0) + 1
        d = min(block.depth // 64, 8)
        st["depth_" + str(d)] = st.get("depth_" + str(d), 0) + 1

    def stats(self):
        return dict(sorted(self.st.items()))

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

    def order(self, waiting, running, now):
        st = self.st
        for w in waiting:
            if w.preempted and w.request not in self.pre:
                self.pre.add(w.request)
                st["preempted"] = st.get("preempted", 0) + 1
        k = "q" + str(min(len(waiting), 4))
        st[k] = st.get(k, 0) + 1
        k = "run" + str(running // 4)
        st[k] = st.get(k, 0) + 1
        return list(range(len(waiting)))
