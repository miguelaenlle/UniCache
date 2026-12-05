"""Earliest deadline first, holding back requests that can no longer make it.

Goodput only counts requests whose first token comes within 2 s, so a request
that has waited past the deadline (minus some slack) is worth nothing more.
Requests that can still make it go first, oldest first; late ones only fill
slots left over below LATE_CAP running requests (cheapest first), so a burst of
new arrivals still finds free slots. Preempted requests go first of all.
A session's later prompt extends its earlier one, so the part already admitted
for that session is likely cached and not counted as work.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, deadline_ms=2000.0, slack_ms=300.0, tok_ms=0.0, late_cap=16,
                 **params):
        self.deadline = float(deadline_ms) - float(slack_ms)
        self.tok_ms = float(tok_ms)    # ms of queue age one uncached token is worth
        self.late_cap = int(late_cap)  # late requests only run below this many running
        self.seen = {}   # session -> longest prompt admitted
        self.prev = {}   # request -> (session, prompt) waiting at the last pass
        self.calls = 0
        self.held = 0
        self.full = 0
        self.preempted = 0

    def order(self, waiting, running, now):
        self.calls += 1
        if running >= 32:
            self.full += 1
        seen = self.seen
        cur = {w.request: (w.session, w.prompt_tokens) for w in waiting}
        for r, (s, p) in self.prev.items():
            if r not in cur and s is not None and p > seen.get(s, 0):
                seen[s] = p
        self.prev = cur
        deadline = self.deadline
        tok_ms = self.tok_ms
        out = []
        fresh = []
        late = []
        for i, w in enumerate(waiting):
            if w.preempted:
                self.preempted += 1
                out.append(i)
                continue
            todo = w.prompt_tokens - w.computed_tokens
            if w.session is not None:
                prev = seen.get(w.session, 0)
                if prev <= w.prompt_tokens:
                    todo -= prev
            if now - w.first_seen > deadline:
                late.append((todo, i))
            else:
                fresh.append((todo * tok_ms + w.first_seen, i))
        fresh.sort()
        out.extend(i for _, i in fresh)
        room = self.late_cap - running - len(out)
        if room > 0 and late:
            late.sort()
            out.extend(i for _, i in late[:room])
        self.held += len(waiting) - len(out)
        return out

    def stats(self):
        return {"calls": self.calls, "held": self.held, "full_passes": self.full,
                "preempted_seen": self.preempted}
