"""Shortest estimated uncached work first, with aging and a wait cap.

The policy infers when a request was admitted (it leaves the waiting list) and
keeps a shadow LRU of sessions: each admitted request makes its session's
prompt (in 16-token blocks) the most recently used, and sessions beyond the
cache capacity are dropped from the cold end. A waiting request whose session
is still in the shadow cache probably reuses that prefix, so its estimated work
is prompt_tokens - cached_prefix; otherwise it is the full prompt. Requests are
sorted by estimated work minus an aging credit; any request waiting longer than
CAP_MS goes first, oldest first, to protect the tail.
"""
from collections import OrderedDict

from kvpolicy.sched_api import SchedPolicy as Base

BLOCK = 16


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=500.0, cap_ms=5000.0, capacity_blocks=12999,
                 prompt_weight=0.0, risk_blocks=5000, risk_weight=1.0, smooth=False,
                 hold_tokens=10 ** 9, hold_ms=1000.0, **params):
        self.hold_tokens = hold_tokens
        self.hold_ms = float(hold_ms)
        self.smooth = bool(smooth)
        self.pw = float(prompt_weight)
        self.risk_blocks = int(risk_blocks)
        self.rw = float(risk_weight)
        self.age = float(age_tokens_per_s) / 1000.0
        self.cap = float(cap_ms)
        self.capacity = int(capacity_blocks)
        self.lru = OrderedDict()   # session -> cached prompt tokens, oldest first
        self.used = 0              # blocks held by self.lru
        self.prev = {}             # request -> (session, prompt_tokens) from last pass
        self.calls = 0
        self.admitted = 0
        self.est_hit = 0
        self.capped = 0

    def _touch(self, s, p):
        old = self.lru.pop(s, None)
        if old is not None:
            self.used -= (old + BLOCK - 1) // BLOCK
        self.lru[s] = p
        self.used += (p + BLOCK - 1) // BLOCK
        while self.used > self.capacity and len(self.lru) > 1:
            _, q = self.lru.popitem(last=False)
            self.used -= (q + BLOCK - 1) // BLOCK

    def order(self, waiting, running, now):
        self.calls += 1
        prev = self.prev
        if prev:
            cur = {w.request for w in waiting}
            for r, (s, p) in prev.items():
                if r not in cur:
                    self.admitted += 1
                    if s is not None:
                        if s in self.lru:
                            self.est_hit += 1
                        self._touch(s, p)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}
        if len(waiting) <= 1:
            return list(range(len(waiting)))

        old = []
        keys = []
        lru = self.lru
        risk = {}
        if self.rw:
            acc = 0
            rb = float(self.risk_blocks)
            for s, q in lru.items():
                acc += (q + BLOCK - 1) // BLOCK
                if acc > rb:
                    break
                risk[s] = self.rw * (1.0 - acc / rb) if self.smooth else self.rw
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited >= self.cap:
                old.append((w.first_seen, i))
                continue
            work = w.prompt_tokens - w.computed_tokens
            if not w.preempted:
                c = lru.get(w.session)
                if c is not None and c <= w.prompt_tokens:
                    work = w.prompt_tokens - c
                    r = risk.get(w.session)
                    if r:
                        work -= r * c
            if work > self.hold_tokens and waited < self.hold_ms:
                continue
            keys.append((work + self.pw * w.prompt_tokens - self.age * waited, i))
        self.capped += len(old)
        old.sort()
        keys.sort()
        return [i for _, i in old] + [i for _, i in keys]

    def stats(self):
        return {"calls": self.calls, "admitted": self.admitted, "est_hit": self.est_hit,
                "capped": self.capped, "shadow_sessions": len(self.lru), "shadow_blocks": self.used}
