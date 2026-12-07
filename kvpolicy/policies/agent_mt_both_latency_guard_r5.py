"""Tiered eviction: output blocks, then never-hit prompt blocks, then reused
prompt blocks, each tier least recently used. FCFS admission. Collects stats."""
from collections import Counter
from itertools import islice

from kvpolicy.api import Policy as Base


def _bucket(x, edges):
    for e in edges:
        if x < e:
            return "<%d" % e
    return ">=%d" % edges[-1]


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # generated-token blocks, never reused
        self.cold = {}  # prompt blocks never hit
        self.hot = {}   # prompt blocks hit at least once
        self.sess_idle = {}  # session -> last time one of its blocks turned idle
        self.sess_seen = set()
        self.c = Counter()
        self.age_rate = 1.0  # prompt tokens of credit per ms waited

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        elif block.hits:
            self.hot[block.id] = None
        else:
            self.cold[block.id] = None
        if block.session is not None:
            self.sess_idle[block.session] = now

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.hot.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.hot.pop(block.id, None)
        if block.hits:
            self.c["ev_hot"] += 1

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        for tier in (self.cold, self.hot):
            if len(v) >= n:
                break
            v.extend(islice(tier, n - len(v)))
        return v

    def order(self, waiting, running, now):
        c = self.c
        for w in waiting:
            if w.first_seen == now and w.session is not None:
                if w.session in self.sess_seen:
                    t = self.sess_idle.get(w.session)
                    if t is not None:
                        c["gap_s " + _bucket((now - t) / 1000, [5, 15, 30, 60, 120, 300, 600])] += 1
                else:
                    self.sess_seen.add(w.session)
        if len(waiting) < 2:
            return [0] if waiting else []
        a = self.age_rate
        return sorted(range(len(waiting)), key=lambda i: (
            not waiting[i].preempted,
            waiting[i].prompt_tokens - a * (now - waiting[i].first_seen)))

    def stats(self):
        return dict(sorted(self.c.items()))
