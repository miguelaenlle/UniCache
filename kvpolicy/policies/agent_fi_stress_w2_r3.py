"""Joint policy: cache-aware shortest-prefill-first admission with aging, and
eviction that drops generated-token blocks first, then LRU, sparing sessions
that have a request waiting to be admitted."""
import heapq

from kvpolicy.api import Policy as Base

AGE_MS = 4000.0      # waiting this long is worth this many tokens of prefill
AGE_TOKENS = 2500.0
HIT_W = 0.05         # a cached prompt token still costs this fraction of a missed one
MAX_RUN = 24     # hold the rest back so idle prefixes survive in the cache
SIZE_MS = 0.0    # per 1000 cached blocks a session holds, its blocks count as this much older
PREFIX = False       # contiguous prefix: worse, shared heads belong to other sessions


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.prompt_blocks = {}  # id -> (session, depth) of cached prompt blocks
        self.sess_depths = {}    # session -> {depth: count} of cached prompt blocks
        self.sess_prefix = {}    # session -> cached prefix in blocks (memo)
        self.waiting_sessions = set()
        self.deferred = 0
        self.nosess = 0
        self.parked = {}         # waiting session -> its idle heap entries set aside
        self.seq = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None:
            return
        self.prompt_blocks[block.id] = (s, block.depth)
        d = self.sess_depths.setdefault(s, {})
        d[block.depth] = d.get(block.depth, 0) + 1
        self.sess_prefix.pop(s, None)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        cls = 0 if block.is_output else (1 if block.session is None else 2)
        if block.session is None:
            self.nosess += 1
        t = now
        if SIZE_MS and block.session is not None:
            d = self.sess_depths.get(block.session)
            t -= SIZE_MS * (sum(d.values()) if d else 0) / 1000.0
        heapq.heappush(self.heap, (cls, t,-block.depth, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        e = self.prompt_blocks.pop(block.id, None)
        if e is None:
            return
        s, depth = e
        d = self.sess_depths[s]
        c = d[depth] - 1
        if c > 0:
            d[depth] = c
        else:
            del d[depth]
            if not d:
                del self.sess_depths[s]
        self.sess_prefix.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, parked = self.waiting_sessions, self.parked
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[4], e[5]
            if idle.get(bid) != stamp:
                continue
            if e[0] == 2 and e[6] in protect:
                # set aside until the session stops waiting (see `order`)
                parked.setdefault(e[6], []).append(e)
                self.deferred += 1
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n and parked:
            # only protected blocks left: take them oldest first
            rest = sorted(e for es in parked.values() for e in es)
            parked.clear()
            for e in rest:
                if idle.get(e[4]) != e[5]:
                    continue
                if len(victims) < n:
                    del idle[e[4]]
                    victims.append(e[4])
                else:
                    heapq.heappush(heap, e)
        return victims

    def cached_blocks(self, s):
        p = self.sess_prefix.get(s)
        if p is None:
            d = self.sess_depths.get(s)
            if not d:
                p = 0
            elif PREFIX:
                p = 0
                while p in d:
                    p += 1
            else:
                p = sum(d.values())
            self.sess_prefix[s] = p
        return p

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        ws = {w.session for w in waiting if w.session is not None}
        self.waiting_sessions = ws
        if self.parked:
            for s in [s for s in self.parked if s not in ws]:
                heap = self.heap
                for e in self.parked.pop(s):
                    heapq.heappush(heap, e)
        keys = []
        for i, w in enumerate(waiting):
            cached = self.cached_blocks(w.session) * bs if w.session is not None else 0
            miss = max(w.prompt_tokens - cached, 0)
            if w.preempted:
                miss = 0
            age = now - w.first_seen
            keys.append((miss + HIT_W * (w.prompt_tokens - miss) - AGE_TOKENS * age / AGE_MS, i))
        keys.sort()
        room = max(MAX_RUN - running, 1)
        return [i for _, i in keys[:room]]

    def stats(self):
        return {"deferred": self.deferred, "nosess_idle": self.nosess, "sessions_cached": len(self.sess_depths)}
