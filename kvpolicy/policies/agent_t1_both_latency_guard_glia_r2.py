"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks of
sessions that have sent only one request (most never return), then prompt
blocks of sessions whose usual return gap is over FAR times the idle age at
which main-class blocks are evicted, then the rest; least recently idle first
within each class.
Admission: fewest estimated uncached prompt tokens first, aged by waiting time."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.idle_cold = {}  # idle prompt blocks of one-request sessions, never hit
        self.idle_far = {}   # idle prompt blocks of sessions with long return gaps
        self.idle = {}       # other idle prompt blocks, oldest first
        self.sess_cached = {}  # session -> prompt blocks it computed still cached
        self.sess_last = {}    # session -> last request id seen
        self.sess_nreq = {}    # session -> requests seen
        self.sess_end = {}     # session -> time its last request's blocks went idle
        self.sess_gap = {}     # session -> EMA of request end -> next arrival, ms
        self.resid = 20000.0   # EMA of idle age of evicted main-class blocks, ms
        self.evict_cold = 0
        self.evict_far = 0
        self.evict_main = 0

    AGE_RATE = 0.5     # tokens of estimated prefill forgiven per ms waited
    FAR = 2.0          # gap / residence ratio above which a session is "far"

    def _seen(self, s, r, now):
        if self.sess_last.get(s) != r:
            self.sess_last[s] = r
            self.sess_nreq[s] = self.sess_nreq.get(s, 0) + 1
            e = self.sess_end.get(s)
            if e is not None and now > e:
                g = self.sess_gap.get(s)
                self.sess_gap[s] = now - e if g is None else 0.7 * g + 0.3 * (now - e)

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output:
            s = block.session
            if s is not None:
                self.sess_cached[s] = self.sess_cached.get(s, 0) + 1
                self._seen(s, block.request, now)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = block.session
        if s is not None:
            self.sess_end[s] = now
        if block.hits == 0 and self.sess_nreq.get(s, 2) < 2:
            self.idle_cold[block.id] = None
        elif self.sess_gap.get(s, 0.0) > self.FAR * self.resid:
            self.idle_far[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_far.pop(block.id, None)

    def on_evicted(self, block, now):
        if block.id in self.idle_out:
            del self.idle_out[block.id]
            return
        if block.id in self.idle_cold:
            del self.idle_cold[block.id]
            self.evict_cold += 1
        elif block.id in self.idle_far:
            del self.idle_far[block.id]
            self.evict_far += 1
        else:
            self.idle.pop(block.id, None)
            self.evict_main += 1
            if block.idle_since is not None:
                self.resid += 0.001 * (now - block.idle_since - self.resid)
        s = block.session
        if s is not None:
            c = self.sess_cached.get(s, 0) - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                self.sess_cached.pop(s, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle_cold, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.idle_far, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        # Fewest estimated uncached tokens first, aged by waiting time.
        sc = self.sess_cached
        bs = self.block_size
        rest = []
        for i, w in enumerate(waiting):
            if w.session is not None:
                self._seen(w.session, w.request, w.first_seen)
            hit = bs * sc.get(w.session, 0) if w.session is not None else 0
            miss = w.prompt_tokens - w.computed_tokens - hit
            if miss < 0:
                miss = 0
            rest.append((miss, i))
        rest.sort()
        return [i for _, i in rest]

    def stats(self):
        return {
            "evict_cold": self.evict_cold,
            "evict_far": self.evict_far,
            "evict_main": self.evict_main,
            "resid_ms": round(self.resid, 1),
        }
