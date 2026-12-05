"""Joint policy: cache-aware eviction plus shortest-uncached-prefill-first admission.

Eviction: generated-token blocks first (never reused), then prompt blocks by
least-recent use of their *session* (a session that was just active is likely
to come back soon), deepest block first so prefixes stay contiguous. Blocks
reused by other requests (shared prefixes) are kept longer.

Admission: order waiting requests by estimated uncached prompt tokens (what the
prefill will cost), minus an aging credit so long prompts are not starved.
"""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 1.0   # waiting 1 s is worth 1000 tokens of prefill
CACHED_BONUS = 3.0       # extra priority per cached prefix token
HIT_BONUS_MS = 0.0        # a block reused before counts as this much more recent


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.seq = 0
        self.sess_last = {}      # session -> last activity time
        self.sess_req = {}       # session -> (latest request, {depth: block id} still cached)
        self.st = {"none_blocks": 0, "out_blocks": 0, "prompt_blocks": 0, "hit_idle": 0,
                   "hit_shared": 0, "evict_never_hit": 0, "evicted": 0}
        self.gaps = []
        self.reqs_per_sess = {}

    # ---- cache ----
    def _key(self, b, now):
        if b.is_output:
            return (0, b.idle_since or now, 0)
        t = self.sess_last.get(b.session, now) if b.session is not None else now
        if b.hits:
            t += HIT_BONUS_MS
        # most sessions never come back; one that already did usually keeps going
        return (1, t, -b.depth)

    def on_cached(self, block, now):
        s = block.session
        st = self.st
        if s is None:
            st["none_blocks"] += 1
        elif block.is_output:
            st["out_blocks"] += 1
        else:
            st["prompt_blocks"] += 1
        if s is not None:
            self.sess_last[s] = now
            if not block.is_output:
                cur = self.sess_req.get(s)
                if cur is None:
                    cur = (block.request, {})
                    self.sess_req[s] = cur
                if cur[0] != block.request:
                    cur = (block.request, cur[1])
                    self.sess_req[s] = cur
                    self.reqs_per_sess[s] = self.reqs_per_sess.get(s, 0) + 1
                cur[1][block.depth] = block.id

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_last[block.session] = max(self.sess_last.get(block.session, now), now)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self._key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle:
            self.st["hit_idle"] += 1
            if block.depth == 0 and block.idle_since is not None and len(self.gaps) < 5000:
                self.gaps.append(now - block.idle_since)
        if block.session is None and block.depth == 0:
            self.st["hit_shared"] += 1
        if block.session is not None:
            self.sess_last[block.session] = now

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.st["evicted"] += 1
        if not block.hits:
            self.st["evict_never_hit"] += 1
        cur = self.sess_req.get(block.session)
        if cur is not None and cur[1].get(block.depth) == block.id:
            del cur[1][block.depth]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def _cached_tokens(self, session):
        cur = self.sess_req.get(session) if session is not None else None
        if cur is None:
            return 0
        d = cur[1]
        k = 0
        while k in d:
            k += 1
        return k * self.block_size

    def order(self, waiting, running, now):
        scores = []
        for i, w in enumerate(waiting):
            c = self._cached_tokens(w.session)
            # a cached prefix can be lost while waiting: admit it while it is there
            cost = max(w.prompt_tokens - c, 0) - w.computed_tokens - CACHED_BONUS * c
            scores.append((cost - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        scores.sort()
        return [i for _, i in scores]

    def stats(self):
        st = dict(self.st)
        g = sorted(self.gaps)
        if g:
            st["gap_q"] = [round(g[int(q * (len(g) - 1))]) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]
            st["gap_n"] = len(g)
        r = sorted(self.reqs_per_sess.values())
        st["sessions"] = len(r)
        if r:
            st["reqs_q"] = [r[int(q * (len(r) - 1))] for q in (0.25, 0.5, 0.75, 0.9, 1.0)]
            st["single_turn_sessions"] = sum(1 for x in r if x == 1)
        return st
