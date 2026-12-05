"""The scheduling-policy interface shared by the simulator and real vLLM.

Once per scheduling pass, before the engine admits waiting requests into the
running batch, the policy sees the waiting queue and returns the order to try
them in. The engine still decides whether each one fits (KV space, token
budget) and stops at the first that does not, as vLLM does. The policy never
sees future requests or how many tokens a request will generate.

A joint policy is one object that does both jobs: a `kvpolicy.api.Policy`
(eviction) that also defines `order(waiting, running, now)` as below.
"""
from __future__ import annotations


class Waiting:
    __slots__ = ("request", "session", "prompt_tokens", "computed_tokens", "preempted", "first_seen")

    def __init__(self, request, session, prompt_tokens, computed_tokens, preempted, first_seen):
        self.request = request                  # opaque request id
        self.session = session                  # the request's session, or None
        self.prompt_tokens = prompt_tokens      # prompt length
        self.computed_tokens = computed_tokens  # tokens already computed (a preempted request keeps none of its KV)
        self.preempted = preempted              # it was running before and lost its place
        self.first_seen = first_seen            # engine clock (ms) when the policy was first shown this request


class SchedPolicy:
    """Base class. Override `order`."""

    def __init__(self, **params):
        pass

    def order(self, waiting: list[Waiting], running: int, now: float) -> list[int]:
        """`waiting` is in current queue order (arrival order, preempted requests first).
        Return positions of `waiting` in the order to admit them. A position you leave
        out is held back: that request is not admitted in this pass (unless the server
        would otherwise sit idle) and you are asked again next pass. A position out of
        range or given twice makes the answer invalid: it is ignored and the queue is
        left as it is."""
        return list(range(len(waiting)))

    def stats(self) -> dict:
        return {}
