"""Joint policy: least recently used eviction that spares the blocks of sessions
likely to return; admission by shortest estimated uncached prefill first, with
aging so long requests are not starved."""
from kvpolicy.api import Policy as Base

DEADLINE_S = 45.0  # every request's admission key reaches 0 after this wait
COLD_FACTOR = 2.0# cold blocks age this many times faster than warm ones
# multi-request sessions return quickly (measured gap: p50 0.9 s, p90 2.5 s),
# so a session that ended this recently is protected as if it were queued
GRACE_MS = 3000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # warm idle block id -> idle time, oldest first
        self.idle_cold = {}  # cold idle block id -> idle time, oldest first
        self.blk = {}  # idle block id -> Block
        self.cached = {}  # session -> prompt blocks of that session in cache
        self.sess_reqs = {}  # session -> number of requests seen
        self.seen = set()  # requests seen
        self.sess_last_idle = {}  # session -> time its last prompt block went idle
        self.waiting_sessions = set()  # sessions in the queue at the last order()
        self.sess_rank = {}  # queued session -> its best position in the last order()

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.cached[s] = self.cached.get(s, 0) + 1

    def on_idle(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.sess_last_idle[s] = now
        # cold: output blocks, and blocks of a session that has sent one request
        if block.is_output or (s is not None and self.sess_reqs.get(s, 0) <= 1):
            self.idle_cold[block.id] = now
        else:
            self.idle[block.id] = now
        self.blk[block.id] = block

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_cold.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.blk.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.cached.get(s, 0) - 1
            if c > 0:
                self.cached[s] = c
            else:
                self.cached.pop(s, None)

    def select_victims(self, n, now):
        # LRU, but blocks of queued and recently ended multi-request sessions go last;
        # cold blocks age COLD_FACTOR times faster than the rest
        protect = set(self.waiting_sessions)
        for s, t in self.sess_last_idle.items():
            if now - t < GRACE_MS and self.sess_reqs.get(s, 0) >= 2:
                protect.add(s)
        victims, deferred = [], []
        cold, warm = iter(self.idle_cold.items()), iter(self.idle.items())
        c, w = next(cold, None), next(warm, None)
        while c is not None or w is not None:
            if w is None or (c is not None and (now - c[1]) * COLD_FACTOR >= now - w[1]):
                bid = c[0]
                c = next(cold, None)
            else:
                bid = w[0]
                w = next(warm, None)
            if self.blk[bid].session in protect:
                deferred.append(bid)
            else:
                victims.append(bid)
                if len(victims) == n:
                    return victims
        # sessions admitted last lose their blocks first; recently ended ones before any queued
        rank = self.sess_rank
        deferred.sort(key=lambda b: -rank.get(self.blk[b].session, 10 ** 6))
        return victims + deferred[: n - len(victims)]

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                if w.session is not None:
                    self.sess_reqs[w.session] = self.sess_reqs.get(w.session, 0) + 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        bs = self.block_size
        keys = []
        for i, w in enumerate(waiting):
            hit = self.cached.get(w.session, 0) * bs if w.session is not None else 0
            est = w.prompt_tokens - min(hit, w.prompt_tokens)
            age = (now - w.first_seen) / 1000.0
            # size-proportional aging: every request's key reaches 0 at DEADLINE_S
            keys.append((est * (1.0 - age / DEADLINE_S), i))
        keys.sort()
        out = [i for _, i in keys]
        rank = {}  # queued session -> its best position in this order
        for pos, i in enumerate(out):
            s = waiting[i].session
            if s is not None and s not in rank:
                rank[s] = pos
        self.sess_rank = rank
        return out
