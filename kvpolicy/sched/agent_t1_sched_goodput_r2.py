"""Goodput-oriented admission order with pass-time-driven admission control.

- Cost of a request = prompt tokens it must still compute; the cached prefix is
  estimated from the session's previous admitted prompt (later turns extend it).
- Requests that can still meet the 2 s TTFT target go first, cheapest first;
  requests that already missed it go last (they are lost anyway).
- The time between passes is the inter-token latency of every running request.
  We keep an EWMA of it and only admit more requests while it is under target,
  and bound the prefill tokens admitted per pass.
"""
import heapq

from kvpolicy.sched_api import SchedPolicy as Base

TTFT_MS = 2000.0


class SchedPolicy(Base):
    def __init__(self, slack_ms=200.0, itl_target_ms=25.0, max_running=32,
                 min_running=4, prefill_budget=8192, alpha=0.1, age_tokens_per_ms=10.0,
                 cache_tokens=12999 * 16, **params):
        self.cache_tokens = int(cache_tokens)
        self.age = float(age_tokens_per_ms)
        self.written = 0
        self.slack = float(slack_ms)
        self.target = float(itl_target_ms)
        self.max_running = int(max_running)
        self.min_running = int(min_running)
        self.prefill_budget = int(prefill_budget)
        self.alpha = float(alpha)
        self.cap = float(min_running)
        self.ewma = 0.0
        self.last_now = None
        self.last = {}        # session -> prompt tokens of its last admitted request
        self.prev = {}        # request -> (session, prompt_tokens) shown last pass
        self.calls = 0
        self.cap_sum = 0.0
        self.hist = [0] * 13

    def order(self, waiting, running, now):
        self.calls += 1
        if self.last_now is not None and running > 0:
            dt = now - self.last_now
            b = 0 if dt <= 0 else min(12, int(dt).bit_length())
            self.hist[b] += 1
            if dt < 1000.0:
                self.ewma += self.alpha * (dt - self.ewma)
        self.last_now = now
        # adapt the concurrency cap toward the ITL target
        if self.ewma > self.target:
            self.cap = max(self.min_running, self.cap - 0.05)
        elif running >= int(self.cap):
            self.cap = min(self.max_running, self.cap + 0.02)
        self.cap_sum += self.cap

        # requests that left the queue were admitted: remember the session prefix
        prev = self.prev
        if prev:
            cur = {w.request for w in waiting}
            last = self.last
            for r, sp in prev.items():
                if r not in cur and sp[0] is not None:
                    # new tokens written to the cache by this admission
                    q = last.get(sp[0])
                    self.written += sp[1] - (q[0] if q and q[0] <= sp[1] else 0)
                    last[sp[0]] = (sp[1], self.written)
        self.prev = {w.request: (w.session, w.prompt_tokens) for w in waiting}

        slots = int(self.cap) - running
        if slots <= 0:
            return []
        last = self.last
        # sessions whose prefix has likely been pushed out of the LRU cache
        stale = self.written - self.cache_tokens
        deadline = now - (TTFT_MS - self.slack)
        fresh = []
        late = []
        for i, w in enumerate(waiting):
            todo = w.prompt_tokens - w.computed_tokens
            if not w.preempted and w.session is not None:
                p = last.get(w.session)
                if p is not None and p[0] <= w.prompt_tokens and p[1] > stale:
                    todo -= p[0]
            if w.first_seen < deadline:
                late.append((todo, i))
            else:
                fresh.append((todo - self.age * (now - w.first_seen), i, todo))
        cand = [(t[2], t[1]) for t in heapq.nsmallest(slots, fresh)]
        if len(cand) < slots:
            cand += heapq.nsmallest(slots - len(cand), late)
        out = []
        budget = self.prefill_budget
        for todo, i in cand:
            if out and todo > budget:
                break
            out.append(i)
            budget -= todo
        return out

    def stats(self):
        return {"sessions": len(self.last), "ewma_pass_ms": round(self.ewma, 2),
                "mean_cap": round(self.cap_sum / max(1, self.calls), 2),
                "dt_log2_hist": self.hist}
