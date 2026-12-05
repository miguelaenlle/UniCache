"""Joint policy: cache-aware eviction plus shortest-remaining-prefill admission.

Eviction: generated-token blocks go first (never reused); then prompt blocks
by idle age, with blocks that were shared (hit) by other requests kept longer.
Admission: estimate each waiting request's uncached prompt from how many prompt
blocks of its session are still cached, and admit the cheapest first, with an
aging term so long prompts are not starved.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 0.0   # idle-age credit per past hit (capped)
AGE_TOKENS_PER_MS = 2.5
CACHED_WEIGHT = 0.1       # a cached prompt token costs about a tenth of a miss
URGENT_MS = 1e18       # waited this long: admit ahead of the cheap ones
SHORT_BLOCKS = 32         # requests under 512 prompt tokens: blocks rarely reused
SHORT_PENALTY_MS = 1e7
MULTI_BONUS_MS = 0.0  # aging: tokens of priority earned per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.req_depth = {}
        self.waiting_sess = set()  # sessions with a request in the queue
        self.sess_prefix = {}  # session -> contiguous cached prompt blocks (approx.)
        self.gaps = defaultdict(int)
        self.cur_sess = {}
        self.sess_reqs = defaultdict(set)
        self.hit_bonus =params.get("hit_bonus", HIT_BONUS_MS)
        self.age = params.get("age", AGE_TOKENS_PER_MS)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            return
        r = block.request
        if block.depth > self.req_depth.get(r, -1):
            self.req_depth[r] = block.depth
        if block.session is not None:
            sp = self.sess_prefix
            if block.depth + 1 > sp.get(block.session, 0):
                sp[block.session] = block.depth + 1
            self.sess_blocks[block.session] += 1
            reqs = self.sess_reqs[block.session]
            if r not in reqs:
                reqs.add(r)

    def on_idle(self, block, now):
        if block.is_output:
            key = -1e18
        else:
            key = now + self.hit_bonus * min(block.hits, 3)
            if self.req_depth.get(block.request, 0) < SHORT_BLOCKS and block.hits == 0:
                key -= SHORT_PENALTY_MS
            if block.session is not None and len(self.sess_reqs.get(block.session, ())) >= 2:
                key += MULTI_BONUS_MS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, -block.depth, self.seq, block.id, block.stamp,
                                   block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle and block.idle_since is not None:
            g = now - block.idle_since
            b = 0
            while b < 8 and g > 1000 * (2 ** b):
                b += 1
            other = block.session != self.cur_sess.get(block.request)
            self.gaps[(b, block.hits > 1, block.depth < 64)] += 1

    def stats(self):
        return {str(k): v for k, v in sorted(self.gaps.items())}

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            if block.depth < self.sess_prefix.get(s, 0):
                self.sess_prefix[s] = block.depth
            c =self.sess_blocks.get(s, 0) - 1
            if c <= 0:
                self.sess_blocks.pop(s, None)
            else:
                self.sess_blocks[s] = c

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, deferred = self.waiting_sess, []
        while heap and len(victims) < n:
            item = heapq.heappop(heap)
            bid, stamp = item[3], item[4]
            if idle.get(bid) == stamp:
                if protect and item[5] in protect:
                    deferred.append(item)
                    continue
                del idle[bid]
                victims.append(bid)
        # blocks of sessions with a waiting request go last
        for item in deferred:
            if len(victims) < n:
                del idle[item[3]]
                victims.append(item[3])
            else:
                heapq.heappush(heap, item)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if self.age is None:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_prefix
        keys = []
        for i, w in enumerate(waiting):
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cached = min(cached, w.prompt_tokens)
            cost = w.prompt_tokens - cached + CACHED_WEIGHT * cached
            waited = now - w.first_seen
            k = cost - self.age * waited
            if waited > URGENT_MS:
                k -= 1e9
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]
