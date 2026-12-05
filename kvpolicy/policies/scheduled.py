"""Run different eviction policies at different times of one replay (online serving).

params: {"schedule": [[start_ms, "policy name or /path/to/policy.py"], ...]}   (start times ascending, first at 0)

Every policy in the schedule receives every cache event from the start, so each one's state is
current when its turn comes; only the policy whose turn it is names the victims and, with
--joint, orders the waiting queue (a policy without `order` leaves the queue first come, first served). A policy that
names a block it should not is handled by the engine as usual (counted, LRU fallback).
"""
import importlib
import importlib.util

from kvpolicy.api import Policy as Base


def load(name):
    if name.endswith(".py"):
        spec = importlib.util.spec_from_file_location("scheduled_" + str(abs(hash(name))), name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(f"kvpolicy.policies.{name}")
    return module.Policy


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, schedule=None, **params):
        super().__init__(capacity_blocks, block_size)
        self.starts = [float(s) for s, _ in schedule]
        names = [n for _, n in schedule]
        self.policies = {n: load(n)(capacity_blocks, block_size) for n in dict.fromkeys(names)}
        self.active = [self.policies[n] for n in names]
        self.all = list(self.policies.values())
        self.calls = [0] * len(names)

    def on_cached(self, block, now):
        for p in self.all:
            p.on_cached(block, now)

    def on_idle(self, block, now):
        for p in self.all:
            p.on_idle(block, now)

    def on_hit(self, block, now, was_idle):
        for p in self.all:
            p.on_hit(block, now, was_idle)

    def on_evicted(self, block, now):
        for p in self.all:
            p.on_evicted(block, now)

    def select_victims(self, n, now):
        i = 0
        while i + 1 < len(self.starts) and now >= self.starts[i + 1]:
            i += 1
        self.calls[i] += 1
        return self.active[i].select_victims(n, now)

    def _slot(self, now):
        i = 0
        while i + 1 < len(self.starts) and now >= self.starts[i + 1]:
            i += 1
        return i

    def order(self, waiting, running, now):
        """Queue order from the policy whose turn it is, if it decides one (run with --joint)."""
        policy = self.active[self._slot(now)]
        if hasattr(policy, "order"):
            return policy.order(waiting, running, now)
        return list(range(len(waiting)))

    def stats(self):
        return {"select_calls_by_slot": self.calls}
