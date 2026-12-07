"""Shortest predicted job first, with aging and a hard wait deadline.

Latency here is dominated by decode: a request holds one of the 32 slots for as
many passes as it generates tokens. Output length is not given, but a session's
next prompt extends the previous one by (previous output + new user message),
so the growth between turns measures output length. We learn the mean growth
per prompt-length bin online and use it as the predicted job size.

Key = predicted output + PREFILL_W * prompt tokens still to compute
      - AGE_TOKENS_PER_S * seconds waited; smallest first.
Requests waiting longer than DEADLINE_S (and preempted ones) go first, oldest
first, so the slowest requests are not made slower than first come, first served.
"""
import math

from kvpolicy.sched_api import SchedPolicy as Base

RATE_TAU_MS = 300000.0

NBINS = 8
# prior mean output by bin (tokens), bins: <256,<512,<1k,<2k,<4k,<8k,<16k,>=16k
PRIOR = [2800.0, 2800.0, 1500.0, 1450.0, 1320.0, 1270.0, 1270.0, 1270.0]
PRIOR_N = 20.0


def pbin(p):
    b = 0
    p >>= 8
    while p and b < NBINS - 1:
        p >>= 1
        b += 1
    return b


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=2.0, deadline_s=1100.0, prefill_w=0.3, **params):
        self.age = float(age_tokens_per_s) / 1000.0
        self.deadline = float(deadline_s) * 1000.0
        self.prefill_w = float(prefill_w)
        self.sum = [PRIOR[b] * PRIOR_N for b in range(NBINS)]
        self.cnt = [PRIOR_N] * NBINS
        self.pred = list(PRIOR)
        self.last = {}          # session -> last admitted prompt length
        self.prev = {}          # request id -> (session, prompt) shown last pass
        self.seen = set()
        self.sess_w = float(params.get("sess_w", 0.5))
        self.sdelta = {}        # request id -> growth over its session's previous prompt
        self.k = float(params.get("fcfs_k", 2.0))
        self.floor = float(params.get("floor_s", 300.0)) * 1000.0
        self.due = {}           # request id -> time after which it goes first
        self.adm = 0.0
        self.busy = 0.0
        self.t_last = 0.0
        self.calls = 0
        self.urgent_calls = 0

    def order(self, waiting, running, now):
        self.calls += 1
        prev = self.prev
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
        # requests that left the queue since last pass were admitted
        for rid, sp in prev.items():
            if rid not in cur:
                self.due.pop(rid, None)
                self.sdelta.pop(rid, None)
                if sp[0] is not None:
                    self.last[sp[0]] = sp[1]
        # admission rate while the queue is busy, exponentially windowed
        if prev:
            admitted = len(prev) - sum(1 for rid in prev if rid in cur)
            dt = now - self.t_last
            decay = math.exp(-dt / RATE_TAU_MS)
            self.adm = self.adm * decay + admitted
            self.busy = self.busy * decay + dt
        self.t_last = now
        self.prev = cur
        rate = self.adm / self.busy if self.busy > 0 and self.adm > 0 else 0.0

        urgent = []
        rest = []
        pred = self.pred
        due = self.due
        for i, w in enumerate(waiting):
            if w.request not in self.seen:
                self.seen.add(w.request)
                # what first come, first served would make it wait: everyone ahead of it
                fcfs = i / rate if rate > 0 else self.deadline
                due[w.request] = w.first_seen + min(self.deadline,
                                                    max(self.floor, self.k * fcfs))
                lp = self.last.get(w.session)
                if lp is not None and w.prompt_tokens > lp:
                    b = pbin(lp)
                    self.sum[b] += w.prompt_tokens - lp
                    self.cnt[b] += 1
                    pred[b] = self.sum[b] / self.cnt[b]
                    self.sdelta[w.request] = w.prompt_tokens - lp
            waited = now - w.first_seen
            if now >= due.get(w.request, 0.0) or w.preempted:
                urgent.append((w.first_seen, i))
                continue
            p = pred[pbin(w.prompt_tokens)]
            d = self.sdelta.get(w.request)
            if d is not None:
                p = (1.0 - self.sess_w) * p + self.sess_w * d
            key = (p
                   + self.prefill_w * (w.prompt_tokens - w.computed_tokens)
                   - self.age * waited)
            rest.append((key, i))
        if urgent:
            self.urgent_calls += 1
            urgent.sort()
        rest.sort()
        return [i for _, i in urgent] + [i for _, i in rest]

    def stats(self):
        return {"calls": self.calls, "urgent_calls": self.urgent_calls,
                "pred": [round(x) for x in self.pred],
                "samples": [round(c - PRIOR_N) for c in self.cnt]}
