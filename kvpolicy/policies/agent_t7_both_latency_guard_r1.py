"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks of
sessions with nothing waiting, oldest session first and each session tail
first; blocks of sessions that have a request in the queue go last.
Admission: shortest predicted work first (uncached prefill + the session's
typical output length), with aging so nobody waits too long.
"""
from collections import OrderedDict

from kvpolicy.api import Policy as Base


class Policy(Base):
    PREFILL_MS = 0.06  # per uncached prompt token
    DECODE_MS = 0.0    # per generated token
    DEAD_MS = 60000.0  # sessions idle this long are evicted first, oldest first
    SIZE_PREF = 0 # then: +1 evict biggest session first, -1 smallest, 0 plain LRU
    SHARED_HITS = 30
    HOT_MS = 30000.0   # a hot block idle this long loses its protection
    STARVE_MS = 1e12
    AGE = 0.06  # score ms forgiven per ms waited

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}
        self.sess = OrderedDict()   # session -> {block id: None}, oldest activity first
        self.where = {}             # idle prompt block id -> session
        self.resident = {}          # session -> resident prompt blocks
        self.waiting = set()        # sessions with a queued request
        self.protected_evictions = 0
        self.seen_req = set()
        self.out_blocks = {}        # session -> output blocks generated
        self.nreq = {}              # session -> requests seen
        self.tot_out = 0
        self.tot_req = 0
        self.st = {"hits": 0, "hit_waiting_sess": 0, "hit_d0": 0, "max_hits": 0,
                   "hit_gt60": 0, "hit_nosess": 0, "victim_calls": 0, "d0_cached": 0}
        self.shared = {}            # idle blocks hit by many requests
        self.chain_t, self.chain_d, self.chain_s = None, 0, None
        self.last_idle = {}       # session -> last time one of its prompt blocks turned idle

    def _note_request(self, s, req):
        if req in self.seen_req:
            return
        self.seen_req.add(req)
        self.nreq[s] = self.nreq.get(s, 0) + 1
        self.tot_req += 1

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output:
            self.out_blocks[s] = self.out_blocks.get(s, 0) + 1
            self.tot_out += 1
        else:
            self.resident[s] = self.resident.get(s, 0) + 1
            if block.depth == 0:
                self.st["d0_cached"] += 1
            self._note_request(s, block.request)

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        if block.hits >= self.SHARED_HITS:
            self.shared[block.id] = now  # often reused (shared prefix, long session head)
            return
        # A finishing request releases its blocks tail to head, so a run of
        # decreasing depth at one timestamp is one request: file every block of
        # the run under the releasing session (the tail's owner), so a shared
        # prefix does not refresh the session that first computed it.
        if now == self.chain_t and block.depth < self.chain_d:
            s = self.chain_s
        else:
            s = self.chain_s = block.session
        self.chain_t, self.chain_d = now, block.depth
        self.last_idle[s] = now
        d = self.sess.get(s)
        if d is None:
            d = self.sess[s] = {}
        else:
            self.sess.move_to_end(s)
        d[block.id] = None
        self.where[block.id] = s

    def _drop(self, bid):
        if self.out_idle.pop(bid, 1) is None or self.shared.pop(bid, None) is not None:
            return
        s = self.where.pop(bid, None)
        if s is not None:
            d = self.sess.get(s)
            if d is not None:
                d.pop(bid, None)
                if not d:
                    del self.sess[s]

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)
        st = self.st
        st["hits"] += 1
        if block.session in self.waiting:
            st["hit_waiting_sess"] += 1
        if block.depth == 0:
            st["hit_d0"] += 1
        if block.hits > st["max_hits"]:
            st["max_hits"] = block.hits
        if block.hits > 60:
            st["hit_gt60"] += 1
        if block.session is None:
            st["hit_nosess"] += 1

    def on_evicted(self, block, now):
        self._drop(block.id)
        if not block.is_output:
            s = block.session
            r = self.resident.get(s, 0) - 1
            if r > 0:
                self.resident[s] = r
            else:
                self.resident.pop(s, None)

    def select_victims(self, n, now):
        self.st["victim_calls"] += 1
        v = []
        for bid in self.out_idle:
            if len(v) >= n:
                return v
            v.append(bid)
        expired = now - self.HOT_MS
        for bid, t in self.shared.items():
            if t > expired or len(v) >= n:
                break
            v.append(bid)
        if len(v) >= n:
            return v
        nexp = len(v) - len(self.out_idle)
        held = []
        live = []
        dead_before = now - self.DEAD_MS
        last = self.last_idle
        for s, d in self.sess.items():
            if s in self.waiting:
                held.append(d)
                continue
            if self.SIZE_PREF and last.get(s, 0) > dead_before:
                live.append(s)
                continue
            for bid in d:
                if len(v) >= n:
                    return v
                v.append(bid)
        if live:
            res = self.resident
            if self.SIZE_PREF == 2:
                live.reverse()  # most recently idle first
            else:
                live.sort(key=lambda s: -self.SIZE_PREF * res.get(s, 0))
            for s in live:
                for bid in self.sess[s]:
                    if len(v) >= n:
                        return v
                    v.append(bid)
        for bid in islice(self.shared, nexp, None):
            if len(v) >= n:
                return v
            v.append(bid)
        for d in held:
            for bid in d:
                if len(v) >= n:
                    return v
                v.append(bid)
                self.protected_evictions += 1
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting = {w.session for w in waiting if w.session is not None}
        for w in waiting:
            self._note_request(w.session, w.request)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        res, bs, age = self.resident, self.block_size, self.AGE
        ob, nr = self.out_blocks, self.nreq
        prior = (self.tot_out + 1.0) / (self.tot_req + 1.0)
        pc, dc = self.PREFILL_MS, self.DECODE_MS * bs
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                k = -1e18
            else:
                s = w.session
                cached = res.get(s, 0) * bs if s is not None else 0
                pred = (ob.get(s, 0) + 2 * prior) / (nr.get(s, 0) + 2)
                waited = now - w.first_seen
                if waited > self.STARVE_MS:
                    k = -1e12 - waited  # overdue: oldest first, ahead of everyone
                else:
                    k = (pc * max(0, w.prompt_tokens - cached) + dc * pred
                         - age * waited)
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"protected_evictions": self.protected_evictions,
                "out_blocks_per_req": self.tot_out / max(1, self.tot_req),
                "req": self.tot_req, **self.st}
