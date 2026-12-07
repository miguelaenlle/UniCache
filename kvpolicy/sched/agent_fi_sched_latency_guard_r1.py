"""Cheapest-uncached-work first, with aging.

A request's cost is the prompt tokens it probably has to compute: its prompt
minus the prefix its session's previous request left in the cache (if that was
admitted recently enough that LRU likely kept it). Smallest cost minus aging
credit goes first. Requests that have waited longer than MAX_WAIT_MS go first
in arrival order, which bounds the tail.
"""
from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, age_tokens_per_s=0.0, max_wait_ms=15000.0,
                 cache_ttl_ms=60000.0, mode=2, hold_on_preempt=0, **params):
        self.hold_on_preempt = int(hold_on_preempt)
        self.mode = int(mode)
        self.age = float(age_tokens_per_s) / 1000.0
        self.max_wait = float(max_wait_ms)
        self.ttl = float(cache_ttl_ms)
        self.last = {}        # session -> (prompt_tokens, admit time)
        self.prev = {}        # request -> (session, prompt_tokens)
        self.calls = 0
        self.hits_est = 0
        self.admitted = 0
        self.nq = self.run_sum = self.q_sum = self.pre = self.full = 0

    def order(self, waiting, running, now):
        self.calls += 1
        cur = {}
        for w in waiting:
            cur[w.request] = (w.session, w.prompt_tokens)
        for r, (s, p) in self.prev.items():
            if r not in cur:
                self.admitted += 1
                if s is not None:
                    self.last[s] = (p, now)
        self.prev = cur

        if waiting:
            self.nq += 1
            self.run_sum += running
            self.q_sum += len(waiting)
            self.pre += sum(1 for w in waiting if w.preempted)
            if running >= 32:
                self.full += 1
        last = self.last
        ttl = self.ttl
        age = self.age
        maxw = self.max_wait
        old = []
        keyed = []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if w.preempted:
                old.append((-1e18 + w.prompt_tokens, i))
                continue
            if waited >= maxw:
                old.append((w.first_seen, i))
                continue
            hit = 0
            if not w.preempted:
                e = last.get(w.session)
                if e is not None and now - e[1] < ttl:
                    hit = min(e[0], w.prompt_tokens)
            if self.mode == 0:
                keyed.append((w.prompt_tokens - hit - age * waited, i))
            elif self.mode == 3:
                keyed.append((w.prompt_tokens + hit - age * waited, i))
            elif self.mode == 2:
                keyed.append((w.prompt_tokens - age * waited, i))
            else:
                keyed.append((0 if hit else 1, w.first_seen, i))
        old.sort()
        if self.hold_on_preempt and old and old[0][0] < -1e17:
            return [i for _, i in old if _ < -1e17]
        keyed.sort()
        return [i for _, i in old] + [k[-1] for k in keyed]

    def stats(self):
        return {"calls": self.calls, "admitted": self.admitted,
                "sessions": len(self.last), "nonempty": self.nq,
                "mean_running": self.run_sum / max(1, self.nq),
                "mean_queue": self.q_sum / max(1, self.nq),
                "preempted_seen": self.pre, "full32": self.full}
