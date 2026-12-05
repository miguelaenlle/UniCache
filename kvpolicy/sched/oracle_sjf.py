"""Privileged reference: shortest job first with the true number of output tokens.

A request's stay in the running batch is set by how many tokens it generates, which no
real scheduler knows in advance. This order reads it from the trace. It is for measuring
how much a perfect size estimate could buy, never something an agent may see.
"""
import json
from collections import defaultdict, deque

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, trace=None, **params):
        self.outputs = defaultdict(deque)  # (session, prompt tokens) -> output tokens, in trace order
        with open(trace) as f:
            for line in f:
                r = json.loads(line)
                self.outputs[(r["session_id"], r["input_length"])].append(r["output_length"])
        self.size = {}
        self.unmatched = 0

    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.size:
                q = self.outputs.get((w.session, w.prompt_tokens))
                if q:
                    self.size[w.request] = q.popleft()
                else:
                    self.size[w.request] = 0
                    self.unmatched += 1
        return sorted(range(len(waiting)), key=lambda i: (self.size[waiting[i].request], i))

    def stats(self):
        return {"requests": len(self.size), "unmatched": self.unmatched}
