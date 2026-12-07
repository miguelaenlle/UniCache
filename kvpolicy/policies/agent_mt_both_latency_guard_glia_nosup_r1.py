"""Joint policy. Eviction: idle blocks by idle time, plus 120 s of extra life per time the
same prefix was computed again after an eviction (at most 240 s), minus 20 ms per block of depth.
Admission: least uncomputed prompt first (a session's still-cached prompt blocks are
subtracted), aged by 1 token per ms waited."""
import heapq

from kvpolicy.api import Policy as Base

RECOMPUTE_LIFE = 120000.0  # ms of extra life per recompute of the same prefix
MAX_LIFE = 240000.0  # cap on the extra life
DEPTH_COST = 20.0  # ms less life per block of depth
AGE = 1.0  # tokens per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.seen = {}  # prefix hash -> times computed
        self.sess_blocks = {}  # session -> its prompt blocks still in cache

    def key(self, block, now):
        # a prefix computed again after eviction is a popular document: keep it longer
        # deep blocks (tails of long prompts) are reused less than shallow shared heads
        recomputes = self.seen.get(block.hash, 1) - 1
        return now + min(RECOMPUTE_LIFE * recomputes, MAX_LIFE) - DEPTH_COST * block.depth

    # ---- cache ----
    def on_cached(self, block, now):
        self.seen[block.hash] = self.seen.get(block.hash, 0) + 1
        s = block.session
        if not block.is_output and s is not None:
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        s = block.session
        if not block.is_output and s is not None:
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)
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
        # least uncomputed prompt first, aged: each ms waited counts as AGE tokens less
        if len(waiting) < 2:
            return list(range(len(waiting)))
        # a follow-up turn whose earlier prompt is still cached only computes the rest
        sb, bs = self.sess_blocks, self.block_size
        keys = []
        for w in waiting:
            left = w.prompt_tokens - w.computed_tokens
            c = sb.get(w.session, 0) if w.session is not None else 0
            if c:
                left = max(left - c * bs, 0)
            keys.append(left - AGE * (now - w.first_seen))
        return sorted(range(len(waiting)), key=lambda i: keys[i])

    def stats(self):
        return {"distinct_prefixes": len(self.seen), "sessions_with_cached_prompt": len(self.sess_blocks)}
