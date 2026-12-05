"""Deadline-aware, cache-aware ordering for a 2 s TTFT target.

Each waiting request gets an estimated prefill cost: its prompt minus the prefix
its session likely still has cached. A session's prefix counts as cached unless
more than `evict_frac` of the cache's capacity in new prompt tokens has been
seen since that session was last seen (LRU would have evicted it by then).

Requests that can still meet the deadline (time waited plus estimated prefill
time under the cutoff) go first, cheapest first. The rest are lost for goodput;
they go last, in arrival order, and only while the batch has room to spare, so
they do not crowd out requests that can still make it.
"""
from kvpolicy.sched_api import SchedPolicy as Base

DEADLINE_MS = 2000.0
CACHE_TOKENS = 7999 * 16


class SchedPolicy(Base):
    def __init__(self, slack_ms=300.0, ms_per_token=0.1, late_below=24,
                 evict_frac=0.8, **params):
        self.slack = float(slack_ms)
        self.ms_per_token = float(ms_per_token)
        self.late_below = int(late_below)
        self.horizon = float(evict_frac) * CACHE_TOKENS
        self.seen = {}      # session -> (longest prompt seen, flow when last seen)
        self.counted = set()
        self.flow = 0.0     # new prompt tokens seen so far (proxy for cache churn)
        self.calls = 0
        self.late_total = 0

    def order(self, waiting, running, now):
        self.calls += 1
        seen = self.seen
        flow = self.flow
        live, late = [], []
        cutoff = DEADLINE_MS - self.slack
        for i, w in enumerate(waiting):
            cached = 0
            prev = seen.get(w.session) if w.session is not None else None
            if prev is not None and flow - prev[1] < self.horizon:
                cached = min(prev[0], w.prompt_tokens)
            cost = w.prompt_tokens - cached
            if w.request not in self.counted:
                self.counted.add(w.request)
                self.flow += cost
            if now - w.first_seen + cost * self.ms_per_token > cutoff:
                late.append(i)
                continue
            live.append((cost, i))
        live.sort()
        out = [i for _, i in live]
        self.late_total += len(late)
        if running + len(out) < self.late_below:
            out.extend(late)
        for w in waiting:
            s = w.session
            if s is not None:
                prev = seen.get(s)
                n = w.prompt_tokens if prev is None or w.prompt_tokens > prev[0] else prev[0]
                seen[s] = (n, self.flow)
        return out

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.seen),
                "flow_tokens": int(self.flow), "late_slots": self.late_total}
