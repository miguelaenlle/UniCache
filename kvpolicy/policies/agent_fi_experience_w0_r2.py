"""Joint policy: output blocks evicted first, then LRU among prompt blocks;
admission by shortest estimated uncached prefill, with aging."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 1.0   # waiting 1 s is worth this many*1000 tokens of priority
OUT_PENALTY = 1e12
HIT_BONUS_MS = 0.0   # each past reuse buys a block this much extra stay
NOSESS_PENALTY_MS = 1e9  # sessionless blocks go right after output blocks


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp
        self.seq = 0
        self.sess_blocks = defaultdict(int)   # session -> cached prompt blocks
        self.blk_sess = {}      # id -> session (prompt blocks only)
        self.waiting_sess = set()
        self.n_order = 0
        self.n_reorder = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1
            self.blk_sess[block.id] = block.session

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = now - OUT_PENALTY
        else:
            k = now + HIT_BONUS_MS * min(block.hits, 4)
            if block.session is None:
                k -= NOSESS_PENALTY_MS
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.blk_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        ws, bsess = self.waiting_sess, self.blk_sess
        deferred = []
        while heap and len(victims) < n:
            ent = heapq.heappop(heap)
            bid, stamp = ent[2], ent[3]
            if idle.get(bid) == stamp:
                if ws and bsess.get(bid) in ws:
                    deferred.append(ent)
                    continue
                del idle[bid]
                victims.append(bid)
        # blocks of waiting sessions go last; put the unused ones back
        for ent in deferred:
            if len(victims) < n:
                del idle[ent[2]]
                victims.append(ent[2])
            else:
                heapq.heappush(heap, ent)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        keys = []
        for i, w in enumerate(waiting):
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            todo = w.prompt_tokens - w.computed_tokens
            hit = min(cached, todo)
            cost = todo - hit + 0.1 * hit
            if w.preempted:
                cost -= 1e9
            keys.append((cost - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        keys.sort()
        out = [i for _, i in keys]
        if out != list(range(len(waiting))):
            self.n_reorder += 1
        return out

    def stats(self):
        return {"order_calls": self.n_order, "reordered": self.n_reorder,
                "sessions_cached": len(self.sess_blocks)}
