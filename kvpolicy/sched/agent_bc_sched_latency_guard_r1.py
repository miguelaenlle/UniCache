"""Shortest estimated uncached work first, with aging.

A session's later requests extend its earlier prompts, so the part of a prompt
likely to be in the cache is the session's last admitted prompt length, if that
was recent enough not to have been evicted. A request's key is the prompt tokens
it probably still has to compute minus AGE tokens for every second it has
waited; smallest key goes first. Aging bounds how long a long prompt can wait.
"""
import math
import statistics

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=250.0, cache_ttl_ms=150000.0,
                 age_tokens_per_s2=2.0, **params):
        self.quad = float(age_tokens_per_s2) / 1e6
        self.inv_tau = 1.0 / float(params.get("tau_ms", 11000.0))
        self.age = float(age_tokens_per_s) / 1000.0
        self.ttl = float(cache_ttl_ms)
        self.last = {}      # session -> (prompt tokens, time last shown/admitted)
        self.calls = 0
        self.with_prev = 0
        self.seen = set()
        self.pre = set()
        self.ptok = 0
        self.big = 0
        self.run_hist = [0] * 34
        self.q_hist = [0] * 6
        self.gap_hist = [0] * 13
        self.t0 = None
        self.t1 = 0
        self.head = None
        self.head_tries = 0
        self.head_admits = 0
        self.adm_lt32 = 0
        self.lt32 = 0
        self.prev_delta = {}
        self.pairs = []

    def order(self, waiting, running, now):
        self.calls += 1
        self.run_hist[min(running, 33)] += 1
        self.q_hist[min(len(waiting) // 10, 5)] += 1
        last = self.last
        age = self.age
        quad = self.quad
        ttl = self.ttl
        keys = []
        for i, w in enumerate(waiting):
            todo = w.prompt_tokens - w.computed_tokens
            s = w.session
            if s is not None and not w.preempted:
                p = last.get(s)
                if p is not None and p[1] != w.request and now - p[2] < ttl:
                    todo -= min(p[0], todo)
            waited = now - w.first_seen
            keys.append(((todo + 64) * math.exp(-waited * self.inv_tau), i))
            if w.preempted and (w.request, w.first_seen) not in self.pre:
                self.pre.add((w.request, w.first_seen))
            if w.request not in self.seen:
                self.seen.add(w.request)
                self.ptok += w.prompt_tokens
                if w.prompt_tokens > 8192:
                    self.big += 1
                if s is not None and s in last:
                    self.with_prev += 1
                    p = last[s]
                    g = now - p[2]
                    self.gap_hist[min(int(g // 5000), 12)] += 1
                    d = w.prompt_tokens - p[0]
                    pd = self.prev_delta.get(s)
                    if pd is not None:
                        self.pairs.append((pd, d))
                    self.prev_delta[s] = d
        keys.sort()
        out = [i for _, i in keys]
        if self.t0 is None:
            self.t0 = now
        self.t1 = now
        ids = set(w.request for w in waiting)
        if self.head is not None:
            self.head_tries += 1
            if self.head not in ids:
                self.head_admits += 1
                if running < 32:
                    self.adm_lt32 += 1
        if running < 32:
            self.lt32 += 1
        self.head = waiting[out[0]].request if out else None
        # Remember what will probably be admitted: record every waiting request
        # as its session's latest prompt once it has been shown.
        for w in waiting:
            s = w.session
            if s is not None:
                p = last.get(s)
                if p is None or p[1] != w.request:
                    last[s] = (w.prompt_tokens, w.request, now)
                else:
                    last[s] = (p[0], p[1], now)
        return out

    def stats(self):
        ds = sorted(d for _, d in self.pairs)
        corr = statistics.correlation([a for a, _ in self.pairs], [b for _, b in self.pairs]) if len(self.pairs) > 2 else 0
        return {"span_s": (self.t1 - (self.t0 or 0)) / 1000, "head_tries": self.head_tries,
                "head_admits": self.head_admits, "calls_running_lt32": self.lt32,
                "gap_hist_5s": self.gap_hist, "delta_corr": corr, "npairs": len(ds),
                "delta_pct": [ds[int(len(ds) * q)] for q in (0.1, 0.25, 0.5, 0.75, 0.9)] if ds else [],
                "q_hist": self.q_hist,
                "calls": self.calls, "requests": len(self.seen),"calls": self.calls, "requests": len(self.seen),
                "with_prev_session": self.with_prev, "preemptions": len(self.pre),
                "mean_prompt": self.ptok / max(1, len(self.seen)), "over_8k": self.big,
                "running_hist": self.run_hist, "queue_hist_by10": self.q_hist}
