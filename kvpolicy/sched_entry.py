"""Bridge between the simulator's scheduling hook and a `SchedPolicy` object.

The fork loads this file (env KVSIM_SCHED) and calls `make_sched_hook(args)`:

  args = {"policy": "sjf" | "/path/to/sched.py"    # built-in name under kvpolicy/sched, or a file defining `SchedPolicy`,
                    | "@evict",                    # or the eviction policy object of this replay, which then must define `order`
          "params": {...}}                         # passed to the policy
"""
from __future__ import annotations

import importlib
import importlib.util
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kvpolicy.sched_api import Waiting  # noqa: E402


def load_sched_class(name: str):
    if name.endswith(".py"):
        spec = importlib.util.spec_from_file_location("kvsim_user_sched", name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(f"kvpolicy.sched.{name}")
    return module.SchedPolicy


class SchedHook:
    def __init__(self, policy):
        self.policy = policy
        self.joint = policy is None  # its stats are reported by the eviction bridge
        self.first_seen: dict[int, float] = {}
        self.calls = 0
        self.longest_queue = 0
        self.seconds = 0.0

    def __call__(self, waiting, running, now):
        t0 = time.perf_counter()
        seen, items = self.first_seen, []
        for request, session, prompt_tokens, computed_tokens, preempted in waiting:
            items.append(Waiting(request, session, prompt_tokens, computed_tokens, preempted,
                                 seen.setdefault(request, now)))
        if len(seen) > 4 * len(items) + 1024:  # forget requests that left the queue
            live = {w.request for w in items}
            self.first_seen = {r: t for r, t in seen.items() if r in live}
        if self.policy is None:  # joint run: the eviction bridge has created the object by now
            from kvpolicy import _shared
            self.policy = _shared.evict_policy
        order = self.policy.order(items, running, now)
        self.calls += 1
        self.longest_queue = max(self.longest_queue, len(items))
        self.seconds += time.perf_counter() - t0
        return list(order)

    def finish(self):
        return {"calls": self.calls, "longest_queue": self.longest_queue,
                "policy_seconds": round(self.seconds, 4),
                "policy": {} if self.joint or self.policy is None else self.policy.stats()}


def make_sched_hook(args: dict):
    if args.get("policy") == "@evict":
        return SchedHook(None)
    cls = load_sched_class(args.get("policy", "fcfs"))
    return SchedHook(cls(**args.get("params", {})))
