"""Output blocks evicted first (never reused). Prompt blocks: least recently
used, but a block that has been reused before counts as idle-since later by
HIT_BONUS_MS per hit (capped), so shared prefixes outlive one-off tails.
Admission stays first come, first served."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 1000.0
HIT_CAP = 3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.qhist = [0] * 6
        self.npre = 0
        self.outblk = {}
        self.reqsess = {}

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        if block.is_output:
            k = -1e18
        else:
            k = now + HIT_BONUS_MS * min(block.hits, HIT_CAP)
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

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
        n = len(waiting)
        self.qhist[min(n, 5)] += 1
        for w in waiting:
            if w.preempted:
                self.npre += 1
        return list(range(n))

    def on_cached(self, block, now):
        if block.is_output:
            self.outblk[block.request] = self.outblk.get(block.request, 0) + 1
            self.reqsess[block.request] = block.session

    def stats(self):
        # output-length correlation within a session: consecutive requests
        by = {}
        for r, s in self.reqsess.items():
            by.setdefault(s, []).append(self.outblk[r])
        pairs = [(a[i], a[i + 1]) for a in by.values() for i in range(len(a) - 1)]
        vals = sorted(self.outblk.values())
        res = {"qhist": self.qhist, "preempted_seen": self.npre,
               "out_blocks_p10_50_90": [vals[len(vals) // 10], vals[len(vals) // 2], vals[9 * len(vals) // 10]] if vals else None,
               "pairs": len(pairs)}
        if len(pairs) > 2:
            import statistics
            res["corr"] = statistics.correlation([p[0] for p in pairs], [p[1] for p in pairs])
        return res
