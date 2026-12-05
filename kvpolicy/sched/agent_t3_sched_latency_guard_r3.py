"""Long prompts first, as far as a wait deadline allows.

On this traffic long prompts tend to get short answers, so admitting them first lowers
the mean, but done blindly it starves short prompts during bursts. Every request gets
a deadline DEADLINE_MS after it was first seen. The policy measures how fast requests
are being admitted and computes how many admissions it can spend out of arrival order
before the request with the least slack (in arrival order) would miss its deadline. It
spends that many on the longest prompts, then admits the rest in arrival order.
Preempted requests always go first (they are part done).
"""
from collections import deque

from kvpolicy.sched_api import SchedPolicy as Base

DEADLINE_MS = 15000.0
RATE_WINDOW_MS = 10000.0
MIN_RATE = 0.5 / 1000.0   # admissions per ms, floor for the rate estimate


class SchedPolicy(Base):
    def __init__(self, deadline_ms=DEADLINE_MS, rate_window_ms=RATE_WINDOW_MS, **params):
        self.deadline = float(deadline_ms)
        self.window = float(rate_window_ms)
        self.prev_ids = set()
        self.admits = deque()     # times of observed admissions
        self.calls = 0
        self.free_sum = 0
        self.tight = 0

    def order(self, waiting, running, now):
        self.calls += 1
        ids = set(w.request for w in waiting)
        gone = len(self.prev_ids - ids)
        self.prev_ids = ids
        admits = self.admits
        for _ in range(gone):
            admits.append(now)
        while admits and admits[0] < now - self.window:
            admits.popleft()
        rate = max(len(admits) / self.window, MIN_RATE)

        n = len(waiting)
        fcfs = sorted(range(n), key=lambda i: (not waiting[i].preempted, waiting[i].first_seen, i))
        # admissions we can spend out of order before someone in fcfs order misses its deadline
        free = n
        for j, i in enumerate(fcfs):
            s = (waiting[i].first_seen + self.deadline - now) * rate - (j + 1)
            if s < free:
                free = s
        free = int(free) if free > 0 else 0
        self.free_sum += min(free, n)
        if free < n:
            self.tight += 1
        if free <= 0:
            return fcfs
        if free >= n:
            return sorted(range(n), key=lambda i: (not waiting[i].preempted, -waiting[i].prompt_tokens, i))
        picks = sorted(range(n), key=lambda i: (not waiting[i].preempted, -waiting[i].prompt_tokens, i))[:free]
        taken = set(picks)
        return picks + [i for i in fcfs if i not in taken]

    def stats(self):
        return {"calls": self.calls, "tight_calls": self.tight,
                "mean_free": round(self.free_sum / max(self.calls, 1), 2)}
