"""Joint policy: output-first, hit-aware LRU eviction; admission by estimated
uncached prefill (shortest first) with aging so long prompts are not starved."""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.6   # one ms of waiting offsets one token of prefill
HIT_BONUS_MS = 20000.0    # a reused block is kept as if it went idle this much later


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.sess = {}      # session -> {depth: number of cached prompt blocks}
        self.blocks = {}    # id -> (session, depth) for cached prompt blocks
        self.reordered = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        return now + (HIT_BONUS_MS if block.hits else 0.0) - block.depth * 1e-3

    def on_cached(self, block, now):
        if block.is_output or block.session is None:
            return
        d = self.sess.setdefault(block.session, {})
        d[block.depth] = d.get(block.depth, 0) + 1
        self.blocks[block.id] = (block.session, block.depth)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        info = self.blocks.pop(block.id, None)
        if info is not None:
            s, dep = info
            d = self.sess.get(s)
            if d is not None:
                c = d.get(dep, 0) - 1
                if c > 0:
                    d[dep] = c
                else:
                    d.pop(dep, None)
                    if not d:
                        del self.sess[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def cached_tokens(self, w):
        d = self.sess.get(w.session)
        if not d:
            return 0
        limit = w.prompt_tokens // self.block_size
        k = 0
        while k < limit and k in d:
            k += 1
        return k * self.block_size

    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        scored = []
        for i, w in enumerate(waiting):
            cost = w.prompt_tokens - self.cached_tokens(w)
            score = cost - AGE_TOKENS_PER_MS * (now - w.first_seen)
            scored.append((0 if w.preempted else 1, score, i))
        scored.sort()
        out = [i for _, _, i in scored]
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"reordered": self.reordered, "sessions_cached": len(self.sess)}
