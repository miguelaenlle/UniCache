"""Joint policy: output-first, session-aware eviction; cache-aware shortest-work-first
admission with aging."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE_MS = 4000.0      # waiting this long is worth one block-worth of priority per ms/...
    TOKENS_PER_MS = 1.5  # aging rate: tokens of compute credit per ms waited
    FCFS = False
    DEAD_FIRST = True
    HIT_BONUS = 10000.0
    TURN_BONUS = 5000.0
    TURN_CAP = 4

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp
        self.seq = 0
        self.sess = {}        # session -> {depth: count} of cached prompt blocks
        self.blocks = {}      # id -> (session, depth, is_output)
        self.sess_reqs = {}   # session -> request ids seen
        self.latest = {}      # session -> latest request
        self.req_blocks = {}  # request -> its blocks
        self.dead = []        # ids of blocks superseded by a later turn
        self.n_dead = 0
        self.n_order = 0
        self.n_reordered = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return (0, 0.0, 0)
        # shared blocks (hit by others) are worth more; then LRU, tail first
        bonus = 0.0
        if block.hits > 0:
            bonus += self.HIT_BONUS
        reqs = self.sess_reqs.get(block.session)
        if reqs is not None:
            bonus += self.TURN_BONUS * min(len(reqs) - 1, self.TURN_CAP)
        return (1, now + bonus, -block.depth)

    def on_cached(self, block, now):
        self.blocks[block.id] = (block.session, block.depth, block.is_output)
        if not block.is_output and block.session is not None:
            d = self.sess.setdefault(block.session, {})
            d[block.depth] = d.get(block.depth, 0) + 1
        s = block.session
        if s is not None:
            self.sess_reqs.setdefault(s, set()).add(block.request)
            prev = self.latest.get(s)
            if prev != block.request:
                # a new turn: the previous turn's blocks it did not reuse are dead
                if prev is not None and self.DEAD_FIRST:
                    for b in self.req_blocks.pop(prev, ()):
                        if b.hits == 0 and b.id in self.blocks:
                            self.dead.append(b.id)
                self.latest[s] = block.request
            self.req_blocks.setdefault(block.request, []).append(block)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        info = self.blocks.pop(block.id, None)
        if info and not info[2] and info[0] is not None:
            d = self.sess.get(info[0])
            if d is not None:
                c = d.get(info[1], 0) - 1
                if c <= 0:
                    d.pop(info[1], None)
                    if not d:
                        del self.sess[info[0]]
                else:
                    d[info[1]] = c

    def select_victims(self, n, now):
        victims, heap, idle, dead = [], self.heap, self.idle, self.dead
        while dead and len(victims) < n:
            bid = dead.pop()
            if bid in idle:
                del idle[bid]
                victims.append(bid)
                self.n_dead += 1
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def cached_tokens(self, session, prompt_tokens):
        d = self.sess.get(session)
        if not d:
            return 0
        limit = prompt_tokens // self.block_size
        k = 0
        while k < limit and k in d:
            k += 1
        return k * self.block_size

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        if self.FCFS or len(waiting) <= 1:
            return list(range(len(waiting)))
        scores = []
        for i, w in enumerate(waiting):
            work = w.prompt_tokens - self.cached_tokens(w.session, w.prompt_tokens)
            if work < 0:
                work = 0
            age = now - w.first_seen
            pri = work - self.TOKENS_PER_MS * age
            scores.append((0 if w.preempted else 1, pri, i))
        scores.sort()
        out = [s[2] for s in scores]
        if out != list(range(len(waiting))):
            self.n_reordered += 1
        return out

    def stats(self):
        return {"order_calls": self.n_order, "reordered": self.n_reordered,
                "sessions_cached": len(self.sess), "dead_evicted": self.n_dead}
