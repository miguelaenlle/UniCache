"""Joint policy: output blocks evicted first, then LRU over prompt blocks
(blocks of sessions with a request waiting are kept while possible);
admission by estimated uncached work (shortest first) with aging."""
import heapq

from kvpolicy.api import Policy as Base

TURN_BONUS_MS = -1000.0# eviction: idle-time credit per turn a session has had
TURN_CAP = 10
AGE_TOKENS_PER_MS = 0.3 # waiting 1 s is worth this many thousand tokens of priority
PROTECT_WAITING = False


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp
        self.seq = 0
        self.sess_depths = {}  # session -> set of cached prompt-block depths
        self.sess_turns = {}
        self.last_req = {}
        self.waiting_sess = set()
        self.n_order = 0
        self.deferred = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            if self.last_req.get(block.session) != block.request:
                self.last_req[block.session] = block.request
                self.sess_turns[block.session] = self.sess_turns.get(block.session, 0) + 1
            self.sess_depths.setdefault(block.session, set()).add(block.depth)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = -1e18
        else:
            k = now + TURN_BONUS_MS * min(self.sess_turns.get(block.session, 0), TURN_CAP)
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = self.sess_depths.get(block.session)
            if s is not None:
                s.discard(block.depth)
                if not s:
                    del self.sess_depths[block.session]

    def select_victims(self, n, now):
        victims, heap, idle, ws = [], self.heap, self.idle, self.waiting_sess
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) == e[3]:
                if e[4] is not None and e[4] in ws:
                    deferred.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        # not enough room otherwise: fall back to the deferred blocks, oldest first
        i = 0
        while len(victims) < n and i < len(deferred):
            bid = deferred[i][2]
            del idle[bid]
            victims.append(bid)
            i += 1
        self.deferred += len(deferred) - i
        for e in deferred[i:]:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def cached_tokens(self, w):
        s = self.sess_depths.get(w.session)
        if not s:
            return 0
        d = 0
        while d in s:
            d += 1
        return min(d * self.block_size, w.prompt_tokens)

    def order(self, waiting, running, now):
        if PROTECT_WAITING:
            self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        self.n_order += 1
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-1e18, i))
                continue
            cost = w.prompt_tokens - self.cached_tokens(w)
            keys.append((cost - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"order_calls": self.n_order, "sessions": len(self.sess_turns),
                "deferred": self.deferred}
