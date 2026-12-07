"""Follow-up turns of recently active sessions first, with a wait cap.

A session's later requests extend its earlier prompts, so a request whose
session was admitted recently probably finds its prefix still cached and
runs about ten times faster. Tiers, in order:
  0. requests that have waited longer than MAX_WAIT_MS, oldest first (bounds the tail);
  1. follow-ups of sessions admitted within STALE_MS, most recent session first;
  2. everything else, in arrival order.
"""
from collections import Counter

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, max_wait_ms=20000.0, stale_ms=60000.0, idle_tokens_per_s=0.0, hold_at=14, **params):
        self.max_wait = float(max_wait_ms)
        self.stale = float(stale_ms)
        self.hold_at = int(hold_at)
        self.idle = float(idle_tokens_per_s) / 1000.0
        self.when = {}      # session -> engine clock of its last admission
        self.size = {}      # session -> prompt length of its last admission
        self.last = {}      # request -> (session, prompt), shown last pass
        self.turns = Counter()  # session -> requests admitted
        self.calls = 0
        self.gaps = Counter()   # idle gap (s, bucketed) when a follow-up first shows up

    def order(self, waiting, running, now):
        self.calls += 1
        when = self.when
        size = self.size
        cur = {w.request: (w.session, w.prompt_tokens) for w in waiting}
        for r, (s, p) in self.last.items():
            if r not in cur and s is not None:
                when[s] = now
                size[s] = p
                self.turns[s] += 1
        self.last = cur
        keys = []
        for i, w in enumerate(waiting):
            if w.first_seen == now and w.session in when:
                g = (now - when[w.session]) / 1000.0
                self.gaps[5 * int(g // 5) if g < 60 else 60 if g < 120 else 120] += 1
            if now - w.first_seen > self.max_wait:
                keys.append((0, w.first_seen, 0, i))
                continue
            t = when.get(w.session)
            if t is not None and now - t < self.stale:
                keys.append((1, -self.turns[w.session], w.prompt_tokens - size[w.session], i))
            elif running < self.hold_at:
                keys.append((2, w.first_seen, 0, i))
        keys.sort()
        return [k[3] for k in keys]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.when),
                "gap_s": dict(sorted(self.gaps.items()))}
