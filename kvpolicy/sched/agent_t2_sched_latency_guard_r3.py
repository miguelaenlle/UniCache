"""First turns first, deep agent turns last, with a wait cap.

Requests are ranked by how many requests their session has sent so far:
first turns, then early turns (2 to DEEP_TURN-1), then deep turns, arrival
order within a class. Any request that has waited CAP_MS goes to the front,
oldest first, which keeps the tail bounded.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, cap_ms=9000.0, deep_turn=6, **params):
        self.cap = float(cap_ms)
        self.deep = int(deep_turn)
        self.turns = {}     # session -> requests seen
        self.known = set()  # requests already counted

    def order(self, waiting, running, now):
        cap, turns, known, deep = self.cap, self.turns, self.known, self.deep
        keyed = []
        for i, w in enumerate(waiting):
            s = w.session
            if w.request not in known:
                known.add(w.request)
                turns[s] = turns.get(s, 0) + 1
            t = turns[s]
            if now - w.first_seen >= cap:
                keyed.append((-1, w.first_seen, i))
            elif t >= deep:
                keyed.append((2, -w.prompt_tokens, i))
            else:
                keyed.append((0 if t == 1 else 1, w.first_seen, i))
        keyed.sort()
        return [k[2] for k in keyed]
