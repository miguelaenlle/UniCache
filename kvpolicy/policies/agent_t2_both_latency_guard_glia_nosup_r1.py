"""Joint policy.

Eviction: least recently idle first, but blocks of sessions that have sent
two or more requests are kept BONUS_MS * n / 2 longer (n = requests seen,
capped at SESS_CAP).

Admission: shortest prompt first, with aging."""
import heapq

from kvpolicy.api import Policy as Base

BONUS_MS = 300000.0     # extra idle lifetime for blocks of multi-request sessions
SESS_CAP = 8            # requests counted per session (bonus scales up to SESS_CAP / 2)
AGING_TOK_PER_MS = 0.4  # each ms of waiting is worth this many prompt tokens

class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}            # id -> stamp of live heap entry
        self.seq = 0
        self.sess_reqs = {}       # session -> set of request ids seen (capped)

    def _note(self, session, request):
        if session is None:
            return
        s = self.sess_reqs.get(session)
        if s is None:
            self.sess_reqs[session] = {request}
        elif len(s) < SESS_CAP:
            s.add(request)

    # ---- cache ----
    def on_cached(self, block, now):
        self._note(block.session, block.request)

    def on_idle(self, block, now):
        n = len(self.sess_reqs.get(block.session, ()))
        # longer sessions are likelier to come back: bonus grows with requests seen
        key = now + BONUS_MS * n / 2 if n >= 2 else now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        keyed = []
        for i, w in enumerate(waiting):
            self._note(w.session, w.request)
            keyed.append((w.prompt_tokens - AGING_TOK_PER_MS * (now - w.first_seen), i))
        keyed.sort()
        return [i for _, i in keyed]

    def stats(self):
        return {"sessions": len(self.sess_reqs)}
