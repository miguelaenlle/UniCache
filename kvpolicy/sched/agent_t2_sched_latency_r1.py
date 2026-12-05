"""Experimental: least-attained-service by session."""
from kvpolicy.sched_api import SchedPolicy as Base

MODE = "turns_then_prompt"
AGE_PER_S = 0.0


class SchedPolicy(Base):
    def __init__(self, mode=MODE, age_per_s=AGE_PER_S, **params):
        self.mode = mode
        self.age = age_per_s / 1000.0
        self.last = {}          # session -> [prompt tokens, admit time, turns, tokens]
        self.prev = {}

    def order(self, waiting, running, now):
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
        for r, (s, p) in self.prev.items():
            if r not in cur and s is not None:
                e = self.last.get(s)
                if e is None:
                    self.last[s] = [p, now, 1, p]
                else:
                    e[3] += max(0, p - e[0])
                    e[0] = p
                    e[1] = now
                    e[2] += 1
        self.prev = cur
        keys = []
        mode = self.mode
        for i, w in enumerate(waiting):
            e = self.last.get(w.session)
            t = 0 if e is None else e[2]
            if mode == "turns_then_prompt":
                k = (t - self.age * (now - w.first_seen), w.prompt_tokens)
            elif mode == "tokens":
                k = ((0 if e is None else e[0]) - self.age * (now - w.first_seen), i)
            else:
                k = (t - self.age * (now - w.first_seen), i)
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"sessions": len(self.last)}
