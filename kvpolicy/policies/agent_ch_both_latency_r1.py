"""Eviction: output blocks, then blocks of short prompts (LRU), then long-prompt
blocks by fewest hits (oldest idle first among ties). Admission: FCFS."""
import heapq
import math
from collections import Counter

from kvpolicy.api import Policy as Base

SHORT = 2048
AGE_RATE = 3.0  # tokens of priority gained per ms waited
AGE_LONG_MS = 12000
MAX_LONG = 99  # long-prompt requests allowed to run at once
LONG_TTL_MS = 30000
HIT_CAP = 2  # long-prompt blocks with at least this many hits rank alike (then LRU)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.tiers = ({}, {})  # output, short-prompt: insertion-ordered, oldest idle first
        self.heap = []  # long-prompt blocks: (hits, seq, id, stamp)
        self.live = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.plen = {}  # request -> prompt tokens
        self.s = Counter()
        self.outb = Counter()
        self.prev = {}
        self.waits = {}
        self.runhist = Counter()
        # long-prompt requests admitted and not yet seen to finish -> admission time.
        # Cache events can arrive late, so entries also expire after LONG_TTL_MS.
        self.run_long = {}
        self.durs = []
        self.longhist = Counter()

    def tier(self, block):
        if block.is_output:
            return 0
        if self.plen.get(block.request, 0) < SHORT:
            return 1
        return 2

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.outb[block.request] += 1

    def on_idle(self, block, now):
        t0 = self.run_long.pop(block.request, None)
        if t0 is not None:
            self.durs.append(now - t0)
        t = self.tier(block)
        if t < 2:
            self.tiers[t][block.id] = None
        else:
            self.seq += 1
            self.live[block.id] = block.stamp
            heapq.heappush(self.heap, (min(block.hits, HIT_CAP), self.seq, block.id, block.stamp))

    def _drop(self, block):
        for t in self.tiers:
            t.pop(block.id, None)
        self.live.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)

    def select_victims(self, n, now):
        out = []
        for d in self.tiers:
            for bid in d:
                if len(out) >= n:
                    return out
                out.append(bid)
        heap, live = self.heap, self.live
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        cur = {}
        for w in waiting:
            if w.request not in self.plen:
                self.plen[w.request] = w.prompt_tokens
            cur[w.request] = w
        for r, w in self.prev.items():
            if r not in cur:
                p = w.prompt_tokens
                g = "s" if p < 512 else ("m" if p < SHORT else "l")
                self.waits.setdefault(g, []).append(now - w.first_seen)
                if p >= SHORT:
                    self.run_long[r] = now
        self.prev = cur
        rl = self.run_long
        if rl:
            for r in [r for r, t0 in rl.items() if now - t0 > LONG_TTL_MS]:
                del rl[r]
        self.runhist[running] += 1
        self.longhist[len(self.run_long)] += 1
        def key(i):
            w = waiting[i]
            wait = now - w.first_seen
            if w.prompt_tokens < SHORT:
                return (0, w.prompt_tokens - wait * AGE_RATE)
            if wait > AGE_LONG_MS:
                return (0, -1e9 + w.first_seen)
            return (1, w.first_seen)
        ranked = sorted(range(len(waiting)), key=key)
        room = MAX_LONG - len(self.run_long)
        out = []
        for i in ranked:
            w = waiting[i]
            if w.prompt_tokens >= SHORT:
                if room <= 0 and now - w.first_seen <= AGE_LONG_MS:
                    continue
                room -= 1
            out.append(i)
        return out

    def stats(self):
        out = {"runhist": dict(sorted(self.runhist.items())),
               "longhist": dict(sorted(self.longhist.items()))}
        d = sorted(self.durs)
        if d:
            out["long_durs"] = [len(d)] + [round(d[len(d) * q // 10]) for q in range(10)] + [round(d[-1])]
        for g, v in self.waits.items():
            v = sorted(v)
            out[g] = [len(v), round(sum(v) / len(v)), round(v[len(v) // 2]),
                      round(v[len(v) * 9 // 10]), sum(x > 1500 for x in v)]
        return out
