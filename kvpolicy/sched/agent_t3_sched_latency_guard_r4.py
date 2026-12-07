"""Shortest predicted output first, with bounded overtaking.

The server is almost always full (32 running), so a request's cost is how long
it holds a slot, i.e. how many tokens it will generate. That is predicted from
what can be seen: for a session's later request, how much its prompt grew since
the session's previous request (the previous answer plus the new message);
otherwise a weak trend in which longer prompts get shorter answers.

A request that later arrivals have overtaken MAX_OVERTAKE times, or that has
waited DEADLINE_MS, goes first, oldest first. That bounds how much later than
first come, first served any request can start, whatever the load.
"""
from bisect import bisect_right, insort

from kvpolicy.sched_api import SchedPolicy as Base

MAX_OVERTAKE = 64
DEADLINE_MS = 13000.0
GROWTH_WEIGHT = 0.6


class SchedPolicy(Base):
    def __init__(self, max_overtake=MAX_OVERTAKE, deadline_ms=DEADLINE_MS,
                 growth_weight=GROWTH_WEIGHT, **params):
        self.k = int(max_overtake)
        self.deadline = float(deadline_ms)
        self.gw = float(growth_weight)
        self.last = {}          # request -> first_seen, for requests waiting last pass
        self.admitted = []      # sorted first_seen of admitted requests still relevant
        self.sess_prompt = {}   # session -> prompt of its latest request
        self.pred = {}          # request -> predicted output tokens
        self.n_late = 0

    def _predict(self, w):
        p = self.pred.get(w.request)
        if p is None:
            s = w.session
            prev = self.sess_prompt.get(s) if s is not None else None
            base = 380.0 - 0.04 * w.prompt_tokens
            if prev is not None and prev < w.prompt_tokens:
                p = self.gw * (w.prompt_tokens - prev) + (1.0 - self.gw) * base
            else:
                p = base
            self.pred[w.request] = p
            if s is not None:
                self.sess_prompt[s] = w.prompt_tokens
        return p

    def order(self, waiting, running, now):
        cur = {w.request: w.first_seen for w in waiting}
        adm = self.admitted
        for r, t in self.last.items():
            if r not in cur:
                insort(adm, t)
                self.pred.pop(r, None)
        self.last = cur
        if waiting:
            # Admissions that arrived before every waiting request no longer matter.
            cut = bisect_right(adm, min(cur.values()))
            if cut > 256:
                del adm[:cut]
        n = len(adm)
        late, rest = [], []
        for i, w in enumerate(waiting):
            t = w.first_seen
            p = self._predict(w)
            if n - bisect_right(adm, t) >= self.k or now - t >= self.deadline:
                late.append((t, i))
            else:
                rest.append((p, i))
        self.n_late += len(late)
        late.sort()
        rest.sort()
        return [i for _, i in late] + [i for _, i in rest]

    def stats(self):
        return {"late_entries": self.n_late}
