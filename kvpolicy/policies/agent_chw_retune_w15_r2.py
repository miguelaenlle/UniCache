"""Eviction: generated-token blocks first (never reused), then prompt blocks by
when they turned idle, shifted by how often they were reused (shared prefixes)
and by whether their session has come back before (multi-turn). Admission:
fewest estimated uncached prompt tokens first, with aging."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 15000.0      # protection per past hit of the block
HIT_CAP = 16                # hits counted at most
SESSION_BONUS_MS = 30000.0  # blocks of sessions already seen with 2+ requests
UNHIT_PENALTY_MS = 5000.0   # never-hit blocks of a session's first request
AGE_TOKENS_PER_MS = 4.0     # queue aging: 1 s of waiting offsets 4k prompt tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_req = {}     # session -> requests seen computing blocks
        self.last_req = {}     # session -> last such request
        self.sess_last = {}    # session -> last request seen waiting
        self.sess_cur = {}     # its prompt length
        self.sess_prompt = {}  # prompt length of the request before it
        self.n = {"evict": 0, "evict_hit": 0, "reordered": 0}

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        multi = self.sess_req.get(block.session, 0) > 1
        if block.hits:
            k += HIT_BONUS_MS * min(block.hits, HIT_CAP)
        elif not multi:
            k -= UNHIT_PENALTY_MS
        if multi:
            k += SESSION_BONUS_MS
        return k

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.sess_req[s] = self.sess_req.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.n["evict"] += 1
        if block.hits:
            self.n["evict_hit"] += 1
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            if waiting:
                self.seen_prompt(waiting[0])
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            # A follow-up turn likely finds its previous prompt in the cache.
            prev = 0
            if w.session in self.sess_last:
                if self.sess_last[w.session] != w.request:
                    prev = self.sess_cur[w.session]
                else:
                    prev = self.sess_prompt.get(w.session, 0)
            if w.preempted:
                est = -1e9
            else:
                est = max(w.prompt_tokens - prev, 0) - AGE_TOKENS_PER_MS * (now - w.first_seen)
            keys.append((est, i))
        keys.sort()
        for w in waiting:
            self.seen_prompt(w)
        out = [i for _, i in keys]
        if out != list(range(len(waiting))):
            self.n["reordered"] += 1
        return out

    def seen_prompt(self, w):
        s = w.session
        if s is not None and w.request != self.sess_last.get(s):
            self.sess_last[s] = w.request
            prev = self.sess_cur.get(s)
            if prev is not None:
                self.sess_prompt[s] = prev
            self.sess_cur[s] = w.prompt_tokens

    def stats(self):
        return dict(self.n)
