"""Shortest estimated work first, with aging and a wait deadline.

A request's work is the prompt tokens it is expected to compute: its prompt
minus the prefix its session probably still has in the cache. A session's
prefix is assumed resident if fewer than RESIDENT tokens have been admitted
since the session was last admitted (LRU evicts in roughly that order).
Waiting time is subtracted from the key at AGE tokens per ms, and any request
that has waited longer than DEADLINE ms goes ahead of all others, oldest
first, which bounds the tail of time-to-first-token.
"""
from math import log2

from kvpolicy.sched_api import SchedPolicy as Base

CACHE_TOKENS = 12999 * 16


class SchedPolicy(Base):
    def __init__(self, age=0.12, quad=3e-6, resident_frac=0.0, deadline=1e12,
                 hit_tier=False, preempt_first=True, beta=0.0, logt=0.0, **params):
        self.age = float(age)
        self.logt = float(logt)
        self.beta = float(beta)
        self.last_p = {}      # session -> last prompt length shown
        self.growth = {}      # session -> prompt growth between its last two turns
        self.g_sum = 0
        self.g_n = 0
        self.preempt_first = preempt_first
        self.quad = float(quad)
        self.hit_tier = hit_tier
        self.resident = resident_frac * CACHE_TOKENS
        self.deadline = float(deadline)
        self.prev = {}        # request -> (session, prompt_tokens, work) shown last pass
        self.sess = {}        # session -> (prompt_tokens, clock at admission)
        self.clock = 0        # cumulative estimated prompt tokens computed
        self.calls = 0
        self.admitted = 0
        self.repeat = 0       # admitted requests whose session was seen before
        self.est_hits = 0
        self.overdue = 0
        self.gap_sum = 0
        self.preempts = 0
        self.preempt_tokens = 0
        self.work_sum = 0
        self.run_hist = [0] * 33

    def order(self, waiting, running, now):
        self.calls += 1
        self.run_hist[min(running, 32)] += 1
        cur = {w.request for w in waiting}
        sess = self.sess
        for r, (s, p, work) in self.prev.items():
            if r not in cur:
                self.admitted += 1
                if work < p:
                    self.est_hits += 1
                if s is not None:
                    e = sess.get(s)
                    if e is not None:
                        self.repeat += 1
                        self.gap_sum += self.clock - e[1]
                self.clock += work
                self.work_sum += p
                if s is not None:
                    sess[s] = (p, self.clock)
        n = len(waiting)
        clock = self.clock
        resident = self.resident
        age = self.age
        deadline = self.deadline
        quad = self.quad
        beta = self.beta
        logt = self.logt
        keys = []
        newprev = {}
        for i in range(n):
            w = waiting[i]
            p = w.prompt_tokens
            work = p - w.computed_tokens
            s = w.session
            if s is not None and not w.preempted:
                e = sess.get(s)
                if e is not None and clock - e[1] < resident:
                    work = p - e[0] if p - e[0] > 16 else 16
            if w.request not in self.prev:
                if w.preempted:
                    self.preempts += 1
                    self.preempt_tokens += p
                elif s is not None:
                    last = self.last_p.get(s)
                    if last is not None and p > last:
                        self.growth[s] = p - last
                        self.g_sum += p - last
                        self.g_n += 1
                    self.last_p[s] = p
            if beta:
                g = self.growth.get(s)
                work += beta * (g if g is not None else self.g_sum / (self.g_n or 1))
            newprev[w.request] = (s, p, work)
            waited = now - w.first_seen
            if w.preempted and self.preempt_first:
                keys.append((-3e18 + i, i))
            elif waited > deadline:
                self.overdue += 1
                keys.append((-2e18 - waited, i))
            elif self.hit_tier and work < p:
                keys.append((-1e18 + work, i))
            else:
                if logt:
                    keys.append((log2(work + 64) - waited / logt, i))
                else:
                    keys.append((work - (age + quad * waited) * waited, i))
        self.prev = newprev
        if n <= 1:
            return list(range(n))
        keys.sort()
        return [k[1] for k in keys]

    def stats(self):
        return {"calls": self.calls, "admitted": self.admitted,
                "repeat": self.repeat, "est_hits": self.est_hits,
                "mean_gap_tokens": self.gap_sum / max(1, self.repeat),
                "overdue_shows": self.overdue, "sessions": len(self.sess),
                "preempts": self.preempts, "preempt_tokens": self.preempt_tokens,
                "admitted_prompt_tokens": self.work_sum,
                "running_hist": self.run_hist}
