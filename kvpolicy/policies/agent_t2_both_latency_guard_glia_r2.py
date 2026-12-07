"""Eviction, in classes, oldest-idle first within each:
  0. generated-token blocks (never reused),
  1. cold: prompt blocks never hit, from sessions that have sent only one request
     (most such sessions never return),
  2. lukewarm: prompt blocks of sessions whose latest request wrote a long
     answer (> 1 output block; the session sends another request ~55-60% of
     the time), plus cold blocks whose request wrote a short one,
  3. warm: the rest (latest request wrote <= 1 output block, as a tool call
     does; the session comes back ~97% of the time).
Admission: first come, first served."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.cls = ({}, {}, {}, {})  # per class: block id -> None, oldest idle first
        self.where = {}      # idle block id -> class
        self.sess_last = {}  # session -> last request seen computing a prompt block
        self.sess_reqs = {}  # session -> requests seen
        self.out_n = {}      # request -> output blocks cached

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_n[block.request] = self.out_n.get(block.request, 0) + 1
            return
        s = block.session
        if s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            c = 0
        else:
            s = block.session
            short = self.out_n.get(self.sess_last.get(s, block.request), 0) <= 1
            cold = block.hits == 0 and self.sess_reqs.get(s, 1) <= 1
            c = 3 if short and not cold else 1 if cold and not short else 2
        self.cls[c][block.id] = None
        self.where[block.id] = c

    def _drop(self, bid):
        c = self.where.pop(bid, None)
        if c is not None:
            del self.cls[c][bid]

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        v = []
        for d in self.cls:
            if len(v) >= n:
                break
            v.extend(islice(d, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        return list(range(len(waiting)))
