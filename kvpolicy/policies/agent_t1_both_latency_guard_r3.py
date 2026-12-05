"""LRU eviction with three refinements; FCFS admission.

1. Generated-token blocks go first (never reused).
2. Prompt blocks of sessions that usually take long to come back go before
   other prompt blocks (LRU among each group).
3. Prefixes of sessions with a request in the queue are spared."""
from itertools import islice

from kvpolicy.api import Policy as Base

LONG_GAP = 60000.0  # ms; sessions whose average gap between turns exceeds this


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}    # idle generated-token blocks
        self.slow = {}   # idle prompt blocks of long-gap sessions: id -> session
        self.idle = {}   # other idle prompt blocks: id -> session, oldest first
        self.waiting = set()  # sessions with a request in the queue
        self.end = {}    # session -> when its last request finished
        self.gap = {}    # session -> average gap between turns, ms
        self.spared = 0

    # ---- cache ----
    def on_idle(self, block, now):
        s = block.session
        if block.is_output or block.hits == 0:
            self.end[s] = now  # computed by the request that just ended
        if block.is_output:
            self.out[block.id] = None
        elif self.gap.get(s, 0.0) > LONG_GAP:
            self.slow[block.id] = s
        else:
            self.idle[block.id] = s

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.slow.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.slow.pop(block.id, None)
        self.out.pop(block.id, None)

    def lru(self, pool, n, v):
        need = n - len(v)
        waiting, spare = self.waiting, []
        for bid, s in pool.items():
            if s is not None and s in waiting:
                spare.append(bid)
                continue
            v.append(bid)
            need -= 1
            if not need:
                break
        for bid in spare:  # move spared blocks behind the rest
            pool[bid] = pool.pop(bid)
        self.spared += len(spare)
        return spare

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) >= n:
            return v
        spare = self.lru(self.slow, n, v)
        if len(v) < n:
            spare += self.lru(self.idle, n, v)
        if len(v) < n:  # only spared blocks left
            v += spare[:n - len(v)]
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        ws = set()
        end, gap = self.end, self.gap
        for w in waiting:
            s = w.session
            ws.add(s)
            e = end.pop(s, None)
            if e is not None:
                g = w.first_seen - e
                o = gap.get(s)
                gap[s] = g if o is None else 0.5 * o + 0.5 * g
        self.waiting = ws
        return list(range(len(waiting)))

    def stats(self):
        g = sorted(self.gap.values())
        return {"spared": self.spared, "slow_idle": len(self.slow), "idle": len(self.idle),
                "sess_gap_q": [round(g[int(q * (len(g) - 1))]) for q in (.1, .25, .5, .75, .9)] if g else []}
