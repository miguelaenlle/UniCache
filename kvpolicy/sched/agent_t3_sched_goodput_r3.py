"""Deadline-aware, cache-aware ordering for goodput.

Goodput only counts requests whose first token arrives within 2 s. So:
  1. Requests that can still make the deadline go first, cheapest estimated
     prefill first. Cost = prompt tokens minus the prefix we expect to find
     cached (the session's previously admitted prompt), minus an aging term.
  2. Requests already past the deadline go last, in arrival order: they no
     longer count, but must still be served eventually.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, deadline_ms=1850.0, age_tokens_per_s=1e7, hold_late=True, **params):
        self.hold_late = bool(hold_late)
        self.deadline = float(deadline_ms)
        self.age = float(age_tokens_per_s) / 1000.0
        self.last_prompt = {}   # session -> prompt length of its last admitted request
        self.prev = {}          # request -> (session, prompt) shown last pass
        self.calls = 0
        self.late = 0

    def order(self, waiting, running, now):
        self.calls += 1
        last = self.last_prompt
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
        for r, (s, p) in self.prev.items():
            if r not in cur and s is not None:
                last[s] = p
        self.prev = cur

        live = []
        late = []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited > self.deadline:
                late.append(i)
                continue
            need = w.prompt_tokens - w.computed_tokens
            prev = last.get(w.session, 0) if w.session is not None else 0
            if 0 < prev <= w.prompt_tokens:
                need -= prev
            live.append((need - self.age * waited, i))
        self.late += len(late)
        live.sort()
        out = [i for _, i in live]
        if not self.hold_late or not out:
            out.extend(late)
        return out

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.last_prompt), "late_slots": self.late}
