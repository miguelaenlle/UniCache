"""Largest cached prefix first, with a deadline for cold requests.

A session's next prompt extends its previous one, so while a request waits its
session's previous prompt sits idle in the LRU cache and may be evicted. The
more tokens at stake, the sooner it goes: a request is treated as if it had
arrived `ms_per_cached_token` ms earlier for every token of its session's
previous prompt. Cold requests (no earlier prompt in the session) have nothing
to lose by waiting, but once one has waited `urgent_ms` it goes first, so the
first turns of sessions are not starved.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, ms_per_cached_token=60.0, short_tokens=512,
                 ms_per_short_token=2.0, urgent_ms=1000.0, max_wait_ms=1e9, stale_ms=60000.0, **params):
        self.k = float(ms_per_cached_token)
        self.short = int(short_tokens)
        self.s = float(ms_per_short_token)
        self.urgent = float(urgent_ms)
        self.max_wait = float(max_wait_ms)
        self.stale = float(stale_ms)
        self.last = {}      # session -> previous prompt length
        self.seen = {}      # request -> (key, cold)
        self.n_warm = 0

    def order(self, waiting, running, now):
        last = self.last
        seen = self.seen
        kept = {}
        keys = []
        late = now - self.urgent
        very_late = now - self.max_wait
        for i, w in enumerate(waiting):
            kc = seen.get(w.request)
            if kc is None:
                prev, t = last.get(w.session, (0, 0.0))
                if prev >= w.prompt_tokens or w.first_seen - t > self.stale:
                    prev = 0
                self.n_warm += prev > 0
                key = w.first_seen - self.k * prev
                if prev == 0 and w.prompt_tokens < self.short:
                    key -= self.s * (self.short - w.prompt_tokens)
                if w.session is not None:
                    last[w.session] = (w.prompt_tokens, w.first_seen)
                kc = (key, prev == 0)
            kept[w.request] = kc
            if (kc[1] and w.first_seen < late) or w.first_seen < very_late:
                keys.append((0, w.first_seen, i))
            else:
                keys.append((1, kc[0], i))
        self.seen = kept
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        return {"warm_est": self.n_warm}
