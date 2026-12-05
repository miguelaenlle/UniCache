"""Joint policy: frequency-weighted LRU eviction (output blocks first, shared
prefix blocks kept longer), shortest-uncached-prompt-first admission with aging."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 60000.0  # each past hit buys this much idle time
MAX_HITS = 16
DEPTH_MS = 0.0         # deeper blocks are less likely to be shared
MULTI_BONUS_MS = 30000.0  # blocks of sessions that have come back
AGE_MS = 5000.0          # waiting this long beats any prompt-size advantage


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.turns = {}      # session -> requests seen
        self.seen = set()
        self.ev = {}
        self.rec = {}
        self.gap = {}
        self.ncalls = 0
        self.nreord = 0

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = -1e18 + now
        else:
            k = now + HIT_BONUS_MS * min(block.hits, MAX_HITS) - DEPTH_MS * block.depth
            if block.session is not None and self.turns.get(block.session, 0) > 1:
                k += MULTI_BONUS_MS
        heapq.heappush(self.heap, (k, -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            multi = block.session is not None and self.turns.get(block.session, 0) > 1
            self.ev[block.hash] = (min(block.hits, 3), min(block.depth // 64, 4), multi, now)

    def on_cached(self, block, now):
        e = self.ev.pop(block.hash, None)
        if e is not None:
            k = "h%d_d%d_m%d" % (e[0], e[1], e[2])
            self.rec[k] = self.rec.get(k, 0) + 1
            g = min(int((now - e[3]) / 10000), 9)
            self.gap[g] = self.gap.get(g, 0) + 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[3], e[4]
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.ncalls += 1
        turns = self.turns
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                if w.session is not None:
                    turns[w.session] = turns.get(w.session, 0) + 1
        if len(waiting) < 2:
            return list(range(len(waiting)))

        def key(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            rem = w.prompt_tokens - w.computed_tokens
            if w.session is not None and turns.get(w.session, 0) > 1:
                rem *= 0.2  # follow-up turn: most of the prompt is cached
            return rem / 8192.0 * AGE_MS - (now - w.first_seen)

        res = sorted(range(len(waiting)), key=key)
        if res != list(range(len(waiting))):
            self.nreord += 1
        return res

    def stats(self):
        return {"rec": self.rec, "gap10s": self.gap, "order_calls": self.ncalls, "reordered": self.nreord,
                "sessions_multi": sum(1 for v in self.turns.values() if v > 1)}
