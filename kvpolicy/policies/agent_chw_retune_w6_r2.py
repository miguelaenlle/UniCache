"""Output blocks first, then LRU eviction; shortest-uncached-prompt-first admission
with aging so long prompts are not starved."""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.2# one ms of waiting offsets this many prompt tokens
HIT_BONUS_MS = 60000.0  # a reused block counts as idle this much later per hit
HIT_CAP = 3
SESS_BONUS_MS = 90000.0  # sessions with a second turn are likely to return
DEPTH_MS = 50.0  # deeper blocks go first: they are useless without their prefix


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_depth = {}  # session -> {depth: count} of cached prompt blocks
        self.sess_reqs = {}  # session -> up to two request ids seen
        self.calls = 0

    # ---- cache ----
    def _key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_BONUS_MS * min(block.hits, HIT_CAP) - DEPTH_MS * block.depth
        if block.session is not None and len(self.sess_reqs.get(block.session, ())) > 1:
            k += SESS_BONUS_MS
        return k

    def on_cached(self, block, now):
        if block.session is not None:
            r = self.sess_reqs.setdefault(block.session, set())
            if len(r) < 2:
                r.add(block.request)
        if block.session is not None and not block.is_output:
            d = self.sess_depth.setdefault(block.session, {})
            d[block.depth] = d.get(block.depth, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self._key(block, now),self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.session is not None and not block.is_output:
            d = self.sess_depth.get(block.session)
            if d is not None:
                c = d.get(block.depth, 0) - 1
                if c <= 0:
                    d.pop(block.depth, None)
                    if not d:
                        del self.sess_depth[block.session]
                else:
                    d[block.depth] = c

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def _cached_tokens(self, w):
        d = self.sess_depth.get(w.session)
        if not d:
            return 0
        k = 0
        while k in d:
            k += 1
        return min(k * self.block_size, w.prompt_tokens)

    def order(self, waiting, running, now):
        self.calls += 1
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        scores = []
        for i, w in enumerate(waiting):
            cost = w.prompt_tokens - w.computed_tokens - self._cached_tokens(w)
            scores.append((cost - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        scores.sort()
        return [i for _, i in scores]

    def stats(self):
        return {"sessions_tracked": len(self.sess_depth)}
