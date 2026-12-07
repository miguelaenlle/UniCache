"""Longest prompt first, with a hard cap on waiting.

The server is limited by its 32 running slots, so waiting time depends on how
long running requests keep generating. On this traffic requests with long
prompts finish sooner overall (shortest prompt first made the mean worse,
longest first made it much better), so waiting requests go longest prompt
first. For a later turn of a session, the growth of its prompt since the
previous turn bounds the previous answer's length; DELTA_WEIGHT of that growth
counts against it, as a hint that this session writes long answers.
A request that has waited URGENT_MS goes before everything else, oldest
first, so short prompts cannot starve.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, urgent_ms=12500.0, delta_weight=25.0, **params):
        self.urgent = float(urgent_ms)
        self.dw = float(delta_weight)
        self.last = {}        # session -> prompt length of its latest request
        self.score = {}       # request -> priority score (lower goes first)
        self.urgent_heads = 0
        self.followups = 0

    def order(self, waiting, running, now):
        oldest = now - self.urgent
        score, last = self.score, self.last
        keys = []
        for i, w in enumerate(waiting):
            r = w.request
            sc = score.get(r)
            if sc is None:
                sc = -w.prompt_tokens
                s = w.session
                if s is not None:
                    p = last.get(s)
                    if p is not None and p < w.prompt_tokens:
                        sc += self.dw * (w.prompt_tokens - p)
                        self.followups += 1
                    last[s] = w.prompt_tokens
                score[r] = sc
            if w.first_seen <= oldest:
                keys.append((1, w.first_seen, i))
            else:
                keys.append((2, sc, -w.first_seen, i))
        keys.sort()
        if keys and keys[0][0] == 1:
            self.urgent_heads += 1
        return [k[-1] for k in keys]

    def stats(self):
        return {"urgent_heads": self.urgent_heads, "followups": self.followups}
