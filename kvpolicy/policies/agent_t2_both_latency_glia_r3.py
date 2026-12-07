"""Eviction: generated-token blocks first, then prompt blocks of sessions seen only
once, then all other prompt blocks, LRU within each tier.
Admission by shortest prompt first, ties oldest first."""
from collections import Counter
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # idle prompt blocks, insertion-ordered: oldest idle first
        self.idle_out = {}  # idle generated-token blocks, same order
        self.idle_cold = {}  # idle prompt blocks of single-request sessions
        self.sess_turns = Counter()  # session -> requests seen (decides the cold tier)
        self.seen = set()  # requests already counted in sess_turns

    # ---- cache ----
    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif self.sess_turns.get(block.session, 1) < 2:
            # block of a session seen once: most such sessions never return
            self.idle_cold[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_cold.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        # generated-token blocks are never reused: evict them before any prompt block
        victims = list(islice(self.idle_out, n))
        if len(victims) < n:
            victims.extend(islice(self.idle_cold, n - len(victims)))
        if len(victims) < n:
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                if w.session is not None:
                    self.sess_turns[w.session] += 1
        keys = sorted((w.prompt_tokens, i) for i, w in enumerate(waiting))
        return [i for _, i in keys]
