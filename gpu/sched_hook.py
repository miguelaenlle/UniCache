"""Scheduling hook for real vLLM 0.33.0: the same `order(waiting, running, now)` policies as the simulator.

STATUS: written on the laptop from the simulator's hook (aisim-sched, sched_hook.rs) and from what
gpu/steplog.py and gpu/kv_hook2.py already use of vLLM. It has NOT run on the cluster and has not been read
against the vLLM 0.33.0 source there. `install` checks the two things it relies on and fails loudly if they
do not hold. First job: parity (policy fcfs must reproduce a run without the hook).

What it does. vLLM's scheduler admits waiting requests from the head of `self.waiting` and stops at the first
that does not fit. Before each pass this module shows the policy the waiting queue, in queue order, and
rewrites the queue in the order the policy returns. Admission itself stays with vLLM.

Holding back. Positions the policy leaves out of its answer are taken off the queue for this pass and put
back, behind the others, when the pass has been formed. They are not held if the engine would have nothing
else to do (nothing running and nothing else waiting). The simulator's rule differs in one corner: there a
held request is still admitted when nothing is running and none of the ordered requests could be admitted.

Relied on (checked in `install`):
  - `scheduler.waiting` is the first come, first served queue: a deque of requests (the server's default
    `--scheduling-policy fcfs`);
  - a request has `request_id`, `num_prompt_tokens`, `num_computed_tokens` and `status`.

Environment: KVSIM_SCHED_ARGS = {"policy": "sjf" | "/path/sched.py" | "@evict", "params": {...}}, as for the
simulator. "@evict": the eviction policy object (KVSIM_POLICY_ARGS) also defines `order`.
"""
from __future__ import annotations

import time
from collections import deque

from kv_hook2 import session_of
from kvpolicy.sched_api import Waiting


class QueueHook:
    def __init__(self, scheduler, policy, clock) -> None:
        self.s = scheduler
        self.policy = policy
        self.clock = clock                      # -> engine clock in ms, shared with the eviction hook in a joint run
        self.first_seen: dict[str, float] = {}
        self.calls = self.reordered = self.invalid = self.held = 0
        self.longest_queue = 0
        self.seconds = 0.0
        try:
            from vllm.v1.request import RequestStatus
            self._preempted = RequestStatus.PREEMPTED
        except Exception:  # an engine without that status: nothing is ever shown as preempted
            self._preempted = object()

    def before(self) -> list:
        """Reorder the waiting queue. -> requests held back for this pass (give them to `after`)."""
        queue = self.s.waiting
        n = len(queue)
        if n == 0:
            return []
        t0 = time.perf_counter()
        now = self.clock()
        reqs = list(queue)
        seen = self.first_seen
        items = []
        for r in reqs:
            items.append(Waiting(r.request_id, session_of(r.request_id) or getattr(r, "session_id", None),
                                 r.num_prompt_tokens, r.num_computed_tokens, r.status == self._preempted,
                                 seen.setdefault(r.request_id, now)))
        if len(seen) > 4 * n + 1024:
            live = {r.request_id for r in reqs}
            self.first_seen = {k: v for k, v in seen.items() if k in live}
        self.calls += 1
        self.longest_queue = max(self.longest_queue, n)
        try:
            order = list(self.policy.order(items, len(self.s.running), now))
        except Exception:
            order = None
        held = []
        mark = [False] * n
        valid = order is not None and len(order) <= n
        if valid:
            for i in order:
                if not isinstance(i, int) or not 0 <= i < n or mark[i]:
                    valid = False
                    break
                mark[i] = True
        if not valid:
            self.invalid += 1
        elif len(order) < n or any(i != k for k, i in enumerate(order)):
            self.reordered += 1
            left_out = [reqs[i] for i in range(n) if not mark[i]]
            queue.clear()
            queue.extend(reqs[i] for i in order)
            if left_out and (order or self.s.running):
                held = left_out
                self.held += len(held)
            else:
                queue.extend(left_out)
        self.seconds += time.perf_counter() - t0
        return held

    def after(self, held: list) -> None:
        if held:
            self.s.waiting.extend(held)

    def stats(self, joint: bool) -> dict:
        try:  # an error in the policy's own counters must never stop the server
            own = {} if joint else self.policy.stats()
        except Exception as e:
            own = {"stats_error": repr(e)}
        return {"calls": self.calls, "reordered": self.reordered, "invalid": self.invalid, "held": self.held,
                "longest_queue": self.longest_queue, "policy_seconds": round(self.seconds, 4), "policy": own}


def install(scheduler, args: dict, kv_hook=None) -> QueueHook:
    """args as for the simulator; kv_hook: the PoolHook of this server when an eviction policy is installed."""
    if not isinstance(scheduler.waiting, deque):
        raise RuntimeError(f"sched_hook needs the first come, first served queue (a deque); found {type(scheduler.waiting).__name__}")
    for name in ("running", "requests"):
        if not hasattr(scheduler, name):
            raise RuntimeError(f"sched_hook: the scheduler has no `{name}`")
    name = args.get("policy", "fcfs")
    if name == "@evict":
        if kv_hook is None or not hasattr(kv_hook.policy, "order"):
            raise RuntimeError("sched_hook: \"@evict\" needs an eviction policy (KVSIM_POLICY_ARGS) that defines `order`")
        policy, clock = kv_hook.policy, kv_hook.now
    else:
        from kvpolicy.sched_entry import load_sched_class

        policy = load_sched_class(name)(**args.get("params", {}))
        t0 = time.perf_counter()
        clock = kv_hook.now if kv_hook is not None else (lambda: (time.perf_counter() - t0) * 1000.0)
    hook = QueueHook(scheduler, policy, clock)
    hook.joint = name == "@evict"
    return hook
