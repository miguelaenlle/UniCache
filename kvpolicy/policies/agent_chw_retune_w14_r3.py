"""Joint policy: eviction keyed when a block turns idle, plus queue ordering.

Eviction: generated-token blocks first (never reused), then prompt blocks by
an LRU clock shifted later for blocks that have been reused (shared prefixes)
and for shallow blocks (a missing head block wastes everything after it)."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 30000.0
SESSION_BONUS_MS = 0.0
DEPTH_BONUS_MS = 0.0
DEPTH_COST_MS = 0.0
FIRST_TURN_PENALTY_MS = 30000.0
MAX_WAIT_MS = 3000.0
RETURNING_FACTOR = 0.2


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.n_out = 0
        self.n_hit_blocks = 0
        self.sess_last = {}
        self.sess_turns = {}
        self.req_idle = {}  # request -> {depth: (id, stamp)} of its idle prompt blocks
        self.n_orphans = 0
        self.gaps = {}

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        bonus = HIT_BONUS_MS * math.log2(1 + block.hits) + DEPTH_BONUS_MS / (1 + block.depth) - DEPTH_COST_MS * block.depth
        turns = self.sess_turns.get(block.session, 1)
        if turns >= 2:
            bonus += SESSION_BONUS_MS  # a session that returned once tends to return again
        elif block.hits == 0:
            bonus -= FIRST_TURN_PENALTY_MS  # most sessions never return
        return (1, now + bonus)

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if not block.is_output:
            self.req_idle.setdefault(block.request, {})[block.depth] = (block.id, block.stamp)
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def _forget(self, block):
        self.idle.pop(block.id, None)
        if block.is_output:
            return None
        blocks = self.req_idle.get(block.request)
        if blocks is not None:
            blocks.pop(block.depth, None)
            if not blocks:
                del self.req_idle[block.request]
        return blocks

    def on_hit(self, block, now, was_idle):
        self._forget(block)
        if was_idle and block.idle_since is not None:
            cat = "shared" if block.hits > 1 else ("sess%d" % min(self.sess_turns.get(block.session, 1), 3))
            gap = now - block.idle_since
            b = "lt10s" if gap < 1e4 else ("lt60s" if gap < 6e4 else "ge60s")
            k = cat + "_" + b
            self.gaps[k] = self.gaps.get(k, 0) + 1

    def on_evicted(self, block, now):
        blocks = self._forget(block)
        if block.is_output:
            self.n_out += 1
            return
        if block.hits:
            self.n_hit_blocks += 1
        # Blocks after a missing one can no longer be reused: evict them first.
        if blocks and (block.depth + 1) in blocks:
            d = block.depth
            for depth, (bid, stamp) in blocks.items():
                if depth > d and self.idle.get(bid) == stamp:
                    self.seq += 1
                    self.n_orphans += 1
                    heapq.heappush(self.heap, ((-1, now), self.seq, bid, stamp))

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
        """Fewest tokens to compute first; a returning session's prompt is
        mostly cached. Requests waiting past MAX_WAIT_MS keep arrival order."""
        if len(waiting) < 2:
            return list(range(len(waiting)))
        turns = self.sess_turns

        def cost(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen > MAX_WAIT_MS:
                return (0, i)
            todo = w.prompt_tokens - w.computed_tokens
            if turns.get(w.session, 0) >= 1:
                todo *= RETURNING_FACTOR
            return (1, todo)

        return sorted(range(len(waiting)), key=cost)

    def stats(self):
        multi = sum(1 for t in self.sess_turns.values() if t > 1)
        return {"evicted_output": self.n_out, "evicted_reused_prompt": self.n_hit_blocks,
                "sessions": len(self.sess_turns), "multi_turn_sessions": multi, "orphans_queued": self.n_orphans, "idle_hit_gaps": self.gaps}
