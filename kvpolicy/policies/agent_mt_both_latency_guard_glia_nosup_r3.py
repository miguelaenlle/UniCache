"""Eviction, in tiers, least recently idle first within each: never-hit blocks,
never-hit blocks of sessions already seen with two or more requests, blocks
hit before. Admission: shortest prompt first, with waiting time buying
priority."""
from collections import Counter

from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE = 0.5          # tokens of priority per ms waited

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}       # never-hit blocks
        self.idle_warm = {}  # never-hit blocks of multi-request sessions
        self.idle_hot = {}   # prompt blocks hit at least once
        self.seen = set()
        self.session_reqs = Counter()

    # ---- cache ----
    def on_idle(self, block, now):
        if block.hits:
            self.idle_hot[block.id] = None
        elif block.session is not None and self.session_reqs[block.session] >= 2:
            self.idle_warm[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_warm.pop(block.id, None)
        self.idle_hot.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_warm.pop(block.id, None)
        self.idle_hot.pop(block.id, None)

    def select_victims(self, n, now):
        out = []
        for tier in (self.idle, self.idle_warm, self.idle_hot):
            for bid in tier:
                if len(out) >= n:
                    return out
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                if w.session is not None:
                    self.session_reqs[w.session] += 1
        age = self.AGE
        return sorted(range(len(waiting)), key=lambda i: (
            not waiting[i].preempted,
            waiting[i].prompt_tokens - age * (now - waiting[i].first_seen)))
