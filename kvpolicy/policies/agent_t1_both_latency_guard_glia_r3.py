"""Joint policy.

Eviction, in this order of preference:
  1. generated-token blocks (never reused), oldest idle first;
  2. "cold" prompt blocks: never hit, from a session that has sent only one
     request so far, or "dead" blocks a session's next request started without reusing;
  3. other prompt blocks, least recently idle first (1% of candidates skipped at random);
  4. blocks of sessions that have a request waiting in the queue (about to be hit).
Admission: first come, first served, only while fewer than MAX_RUN requests run.
"""
import random

from kvpolicy.api import Policy as Base

_MISS = object()

MAX_RUN = 29
NOISE_P = 0.01


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # insertion-ordered: oldest idle first
        self.cold = {}         # cold or dead prompt blocks: id -> session
        self.idle = {}         # other prompt blocks: id -> session
        self.sidle = {}        # session -> {id: None} its blocks in self.idle
        self.waiting_sessions = set()
        self.last_req = {}     # session -> last request seen
        self.nreq = {}         # session -> requests seen
        self.rng = random.Random(1)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            return
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.nreq[s] = self.nreq.get(s, 0) + 1
            # the new request has taken its hits: the session's still-idle blocks are dead
            for bid in self.sidle.pop(s, ()):
                del self.idle[bid]
                self.cold[bid] = s

    def on_idle(self, block, now):
        s = block.session
        if block.is_output:
            self.out_idle[block.id] = None
        elif block.hits == 0 and self.nreq.get(s, 1) <= 1:
            self.cold[block.id] = s
        else:
            self.idle[block.id] = s
            self.sidle.setdefault(s, {})[block.id] = None

    def _drop(self, bid):
        if self.cold.pop(bid, _MISS) is not _MISS:
            return
        s = self.idle.pop(bid, _MISS)
        if s is not _MISS:
            d = self.sidle.get(s)
            if d is not None:
                d.pop(bid, None)
                if not d:
                    del self.sidle[s]
        self.out_idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                break
            victims.append(bid)
        ws = self.waiting_sessions
        held = []
        for tier in (self.cold, self.idle):
            if len(victims) >= n:
                break
            for bid, s in tier.items():
                if len(victims) >= n:
                    break
                if s is not None and s in ws:
                    held.append(bid)
                    continue
                if tier is self.idle and self.rng.random() < NOISE_P:
                    continue
                victims.append(bid)
        for bid in held:
            if len(victims) >= n:
                break
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        return list(range(min(len(waiting), max(0, MAX_RUN - running))))
