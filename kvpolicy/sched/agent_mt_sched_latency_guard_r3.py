"""Shortest estimated prefill first, with aging and a hard wait cap.

A request's cost is the prompt tokens it is expected to compute: for a later
turn of a session whose previous prompt was seen recently, the previous
prompt is probably still cached, so only the new suffix counts. Cost minus
AGE tokens per second waited orders the queue; any request that has waited
longer than CAP ms goes first, oldest first, to protect the tail.
"""
from kvpolicy.sched_api import SchedPolicy as Base

AGE_TOKENS_PER_S = 0.0
CAP_MS = 12000.0
CACHE_TTL_MS = 0.0
HOLD_RUNNING = 16
HOLD2_RUNNING = 10
HOLD2_TOKENS = 16000
HOLD_TOKENS = 8000


class SchedPolicy(Base):
    def __init__(self, **params):
        self.age = AGE_TOKENS_PER_S / 1000.0
        self.last = {}   # session -> (prompt_tokens, time last shown)
        self.capped = 0

    def _cost(self, w, now):
        if w.preempted:
            return w.prompt_tokens
        prev = self.last.get(w.session)
        if prev is not None and prev[0] < w.prompt_tokens and now - prev[1] < CACHE_TTL_MS:
            return w.prompt_tokens - prev[0]
        return w.prompt_tokens

    def order(self, waiting, running, now):
        old, rest = [], []
        for i, w in enumerate(waiting):
            wait = now - w.first_seen
            if wait >= CAP_MS:
                old.append((-wait, i))
            else:
                c = self._cost(w, now)
                held = ((running >= HOLD_RUNNING and c > HOLD_TOKENS)
                        or (running >= HOLD2_RUNNING and c > HOLD2_TOKENS))
                rest.append((c - self.age * wait, held, i))
        if old:
            self.capped += 1
            old.sort()
        rest.sort()
        out = [i for _, i in old] + [i for _, held, i in rest if not held]
        for w in waiting:
            if w.session is not None:
                self.last[w.session] = (w.prompt_tokens, now)
        return out

    def stats(self):
        return {"capped_passes": self.capped}
