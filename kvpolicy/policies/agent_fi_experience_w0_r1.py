"""Joint policy: eviction drops generated-token blocks first, then least recently
used prompt blocks (blocks reused by many requests get extra protection).
Admission runs the request with the least uncached prompt work first, with aging
so long prompts are not starved."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 0.0
ONESHOT_PENALTY_MS = 0.0  # unreused blocks of a first-turn session go early   # protection per past hit, capped
HIT_CAP = 3
TURN_BONUS_MS = 0.0   # protection per earlier turn of the block's session
TURN_CAP = 3
AGE_TOKENS_PER_MS = 2.0
BASE_TOKENS = 0  # aging: waiting 1 ms offsets this many tokens of work


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp
        self.seq = 0
        self.sess_cached = defaultdict(int)  # session -> cached prompt blocks
        self.blk_sess = {}
        self.waiting_sessions = set()
        self.sess_turns = defaultdict(int)
        self.sess_last_req = {}

    def stats(self):
        hist = defaultdict(int)
        for t in self.sess_turns.values():
            hist[min(t, 10)] += 1
        return {"sessions": len(self.sess_turns), "turn_hist": dict(hist)}

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_cached[s] += 1
            self.blk_sess[block.id] = s
            if self.sess_last_req.get(s) != block.request:
                self.sess_last_req[s] = block.request
                self.sess_turns[s] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18
        else:
            t = self.sess_turns.get(block.session, 1)
            key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP) + TURN_BONUS_MS * min(t - 1, TURN_CAP)
            if t <= 1 and block.hits == 0:
                key -= ONESHOT_PENALTY_MS
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.blk_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_cached[s] - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                del self.sess_cached[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, bsess, held = self.waiting_sessions, self.blk_sess, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if protect and bsess.get(bid) in protect:
                    held.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        while held and len(victims) < n:
            e = held.pop(0)
            del idle[e[2]]
            victims.append(e[2])
        for e in held:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sc = self.sess_cached
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}

        def cost(i):
            w = waiting[i]
            cached = sc.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0) + BASE_TOKENS
            return work - AGE_TOKENS_PER_MS * (now - w.first_seen)

        return sorted(range(len(waiting)), key=cost)
