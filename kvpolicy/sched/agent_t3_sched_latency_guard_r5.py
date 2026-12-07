"""Cheapest-estimated-prefill first, with aging and a hard waiting deadline.

A request's cost is the prompt tokens it probably still has to compute: its
prompt minus the longest prompt its session sent before (later turns extend
earlier prompts, so that prefix is likely cached). Smallest cost minus aging
goes first. Anything that has waited longer than DEADLINE_MS goes ahead of
everything, oldest first, which bounds the tail.
"""
from kvpolicy.sched_api import SchedPolicy as Base

AGE_TOKENS_PER_S = 5.0
DEADLINE_MS = 13000.0
HIT_DISCOUNT = 0.0
SIGN = -1.0
REPEAT_BONUS = -3000.0


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=AGE_TOKENS_PER_S, deadline_ms=DEADLINE_MS, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.deadline = float(deadline_ms)
        self.last_prompt = {}   # session -> longest prompt seen
        self.seen = set()
        self.n_req = 0
        self.n_repeat = 0
        self.n_late = 0
        self.pending = {}
        self.qhist = [0] * 5
        self.rhist = [0] * 9
        self.full_multi = 0
        self.n_diff = 0

    def order(self, waiting, running, now):
        last = self.last_prompt
        late = []
        keyed = []
        for i, w in enumerate(waiting):
            s = w.session
            prev = last.get(s, 0) if s is not None else 0
            if w.request not in self.seen:
                self.seen.add(w.request)
                self.n_req += 1
                if prev:
                    self.n_repeat += 1
            waited = now - w.first_seen
            if waited > self.deadline:
                late.append((w.first_seen, i))
                continue
            cost = w.prompt_tokens - w.computed_tokens
            if prev and not w.preempted:
                cost -= HIT_DISCOUNT * min(prev, cost)
            k = SIGN * cost - self.age * waited
            if prev:
                k -= REPEAT_BONUS
            keyed.append((k, i))
        # requests that left the queue since last pass were admitted: their
        # prompt is now (probably) cached for the session's next turn
        cur = {w.request for w in waiting}
        for r, (s, p) in self.pending.items():
            if r not in cur and s is not None and p > last.get(s, 0):
                last[s] = p
        self.pending = {w.request: (w.session, w.prompt_tokens) for w in waiting}
        if late:
            self.n_late += 1
            late.sort()
        keyed.sort()
        out = [i for _, i in late] + [i for _, i in keyed]
        n = len(waiting)
        b = 0 if n == 0 else 1 if n == 1 else 2 if n <= 4 else 3 if n <= 16 else 4
        self.qhist[b] += 1
        self.rhist[min(running, 32) // 4] += 1
        if n > 1 and running >= 32:
            self.full_multi += 1
        if out != list(range(n)):
            self.n_diff += 1
        return out

    def stats(self):
        return {"requests": self.n_req, "repeat_session": self.n_repeat,
                "passes_with_late": self.n_late, "qhist_0_1_4_16_more": self.qhist,
                "running_by4": self.rhist, "full_multi": self.full_multi,
                "diff": self.n_diff}
