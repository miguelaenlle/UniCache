"""Joint policy.

Eviction tiers, least recently idle first within each: generated-token blocks
(never reused) -> never-hit prompt blocks -> never-hit blocks of sessions seen
2+ times (`multi`) -> previously-hit blocks (`shared`) -> blocks of sessions
with a request waiting (`prot`, the prefix that request will reuse).

Admission: ascending (estimated new blocks - wait_ms / W): small needs first,
every request gains one block of priority per W ms waited. The oldest request
waiting past RESERVE that does not fit reserves its room: it alone is offered."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    W = 50.0           # ms of waiting worth one block of need
    RESERVE = 50000.0  # past this wait, a non-fitting request reserves room: only it is offered
    MULTI = 2          # requests seen before a session's blocks go to `multi`

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}  # idle output blocks
        self.idle = {}      # idle never-hit prompt blocks
        self.multi = {}     # idle never-hit prompt blocks of sessions seen MULTI+ times
        self.shared = {}    # idle prompt blocks that were hit before
        self.prot = {}      # idle prompt blocks of sessions now waiting
        self.sess_idle = {}  # session -> {id: block} of its idle prompt blocks
        self.sess_cached = {}  # session -> prompt blocks of it in the cache
        self.sess_reqs = {}    # session -> requests seen in the queue
        self.wait_sess = set()
        self.in_cache = 0
        self.inq = set()       # requests waiting at the last order() call
        self.reserved = 0

    def _tier(self, b):
        if b.hits:
            return self.shared
        if self.sess_reqs.get(b.session, 0) >= self.MULTI:
            return self.multi
        return self.idle

    # ---- cache ----
    def on_cached(self, block, now):
        self.in_cache += 1
        if not block.is_output:
            s = block.session
            self.sess_cached[s] = self.sess_cached.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        s = block.session
        si = self.sess_idle.get(s)
        if si is None:
            si = self.sess_idle[s] = {}
        si[block.id] = block
        if s in self.wait_sess:
            self.prot[block.id] = None
        else:
            self._tier(block)[block.id] = None

    def _forget(self, block):
        bid = block.id
        self.idle.pop(bid, None)
        self.multi.pop(bid, None)
        self.shared.pop(bid, None)
        self.prot.pop(bid, None)
        self.out_idle.pop(bid, None)
        si = self.sess_idle.get(block.session)
        if si is not None:
            si.pop(bid, None)
            if not si:
                del self.sess_idle[block.session]

    def on_hit(self, block, now, was_idle):
        self._forget(block)

    def on_evicted(self, block, now):
        self.in_cache -= 1
        if not block.is_output:
            s = block.session
            left = self.sess_cached.get(s, 0) - 1
            if left > 0:
                self.sess_cached[s] = left
            else:
                self.sess_cached.pop(s, None)
        self._forget(block)

    def select_victims(self, n, now):
        victims = []
        for tier in (self.out_idle, self.idle, self.multi, self.shared, self.prot):
            if len(victims) >= n:
                break
            victims.extend(islice(tier, n - len(victims)))
        return victims

    def _avail(self):
        # blocks not held by a running request: free + idle
        idle = (len(self.out_idle) + len(self.idle) + len(self.multi)
                + len(self.shared) + len(self.prot))
        return self.capacity_blocks - self.in_cache + idle

    def _protect(self, waiting):
        ws = {w.session for w in waiting}
        old = self.wait_sess
        if ws == old:
            return
        prot = self.prot
        for s in ws - old:
            for bid, b in self.sess_idle.get(s, {}).items():
                self._tier(b).pop(bid, None)
                prot[bid] = None
        for s in old - ws:
            for bid, b in self.sess_idle.get(s, {}).items():
                if prot.pop(bid, 0) is None:
                    self._tier(b)[bid] = None
        self.wait_sess = ws

    # ---- queue ----
    def order(self, waiting, running, now):
        self._protect(waiting)
        cur = set()
        for w in waiting:
            r = w.request
            cur.add(r)
            if r not in self.inq and not w.preempted:
                self.sess_reqs[w.session] = self.sess_reqs.get(w.session, 0) + 1
        self.inq = cur
        if not waiting:
            return []
        bs, sc, W = self.block_size, self.sess_cached, self.W
        room = self._avail()
        keys = []
        big = None  # (first_seen, i) of the oldest very long waiter that does not fit
        for i, w in enumerate(waiting):
            raw = -(-w.prompt_tokens // bs) - sc.get(w.session, 0)
            wait = now - w.first_seen
            if wait > self.RESERVE and raw > room and (big is None or w.first_seen < big[0]):
                big = (w.first_seen, i)
            keys.append((raw - wait / W, i))
        if big is None:
            keys.sort()
            return [k[1] for k in keys]
        # Reserve its room: offer only it, so freed blocks accumulate until it fits.
        self.reserved += 1
        return [big[1]]

    def stats(self):
        return {"reserved_passes": self.reserved}
