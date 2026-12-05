"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks in
LRU order, skipping blocks of sessions that have a request waiting in the
queue (those are about to be reused) until nothing else is left.

Admission: shortest estimated prefill first (prompt minus what the session
has cached), with an age cap: requests waiting longer than AGE_CAP_MS, and
preempted ones, go first in arrival order to bound the tail.
"""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_CAP_MS = 3_800_000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.idle = {}       # idle prompt blocks -> session, oldest first
        self.sess_blocks = defaultdict(int)  # cached prompt blocks per session
        self.waiting_sess = set()
        self.aged = 0
        self.protected_evicted = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            if len(out) >= n:
                return out
            out.append(bid)
        ws = self.waiting_sess
        kept = []
        for bid, s in self.idle.items():
            if len(out) >= n:
                return out
            if s is not None and s in ws:
                kept.append(bid)
            else:
                out.append(bid)
        for bid in kept:
            if len(out) >= n:
                break
            out.append(bid)
            self.protected_evicted += 1
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sb = self.sess_blocks
        cutoff = now - AGE_CAP_MS
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        old, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted or w.first_seen <= cutoff:
                old.append(i)
            else:
                cached = sb.get(w.session, 0) * bs if w.session is not None else 0
                rest.append((max(w.prompt_tokens - cached, 0), w.first_seen, i))
        if old:
            self.aged += 1
        rest.sort()
        return old + [i for _, _, i in rest]

    def stats(self):
        return {"aged_passes": self.aged, "protected_evicted": self.protected_evicted,
                "sessions_cached": len(self.sess_blocks)}
