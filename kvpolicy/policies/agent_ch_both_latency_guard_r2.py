"""Tiered eviction + short-job-first admission with a cap on long requests.

Eviction: output blocks first, then prompt blocks of short requests (never
reused in this traffic), both oldest idle first. Remaining prompt blocks are
ranked by idle time plus W ms per past hit (capped), so frequently reused
prefixes outlive one-off ones but still age out.

Admission: order by first_seen + K * estimated tokens to compute, so short
prompts jump ahead but long ones age into the front."""
import heapq

from kvpolicy.api import Policy as Base

SHORT_DEPTH = 128     # blocks: requests whose prompt is under 2k tokens
CAP = 4               # hits beyond this earn nothing more
W = 60000.0          # ms of extra idle life per past hit
K = 0.6              # ms of priority per prompt token
LONG = 2048           # prompts this long may be repeats of a cached one
REPEAT_MS = 60000.0
REPEAT_FRAC = 0.1


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}      # insertion-ordered: oldest idle first
        self.short = {}
        self.heap = []
        self.live = {}     # block id -> stamp of its live heap entry
        self.seq = 0
        self.reqmax = {}   # request -> deepest prompt block
        self.lens = {}     # long prompt length -> when last seen
        self.cost = {}     # waiting request -> estimated tokens to compute

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.depth > self.reqmax.get(block.request, -1):
            self.reqmax[block.request] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        elif not block.hits and self.reqmax.get(block.request, 0) < SHORT_DEPTH:
            self.short[block.id] = None
        else:
            self.seq += 1
            self.live[block.id] = block.stamp
            heapq.heappush(self.heap, (now + W * min(block.hits, CAP), self.seq,
                                       block.id, block.stamp))

    def _drop(self, bid):
        self.out.pop(bid, None)
        self.short.pop(bid, None)
        self.live.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)
        if block.depth == 0:
            self.reqmax.pop(block.request, None)

    def select_victims(self, n, now):
        out = []
        for d in (self.out, self.short):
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
    def _cost(self, w):
        """Prompt tokens likely to be computed. A long prompt whose exact length
        was seen recently is probably a repeat that hits the cache."""
        c = self.cost.get(w.request)
        if c is None:
            p = w.prompt_tokens
            c = p
            if p >= LONG:
                last = self.lens.get(p)
                if last is not None and w.first_seen - last < REPEAT_MS:
                    c = p * REPEAT_FRAC
                self.lens[p] = w.first_seen
            self.cost[w.request] = c
        return c

    def order(self, waiting, running, now):
        ids = {w.request for w in waiting}
        for r in [r for r in self.cost if r not in ids]:
            del self.cost[r]
        keys = [(not w.preempted, w.first_seen + K * self._cost(w)) for w in waiting]
        return sorted(range(len(waiting)), key=lambda i: keys[i])
