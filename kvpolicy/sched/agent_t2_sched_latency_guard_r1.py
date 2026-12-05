"""Shortest predicted job first, but only where the slack allows it.

Job size: a session's next request arrives some time after its previous one
was admitted; that gap is the previous request's run time plus think time, so
the smallest gap a session has shown bounds how long its requests run.
Sessions not yet measured get PRIOR_MS.

Tail guard: every request has a deadline first_seen + DEADLINE_MS. In arrival
order, request k would be admitted about (k + 1) / rate from now, where rate is
the measured admission rate. A shorter job may jump ahead of older requests
only if each one it passes still keeps at least one admission's worth of slack.
The first FRONT positions are chosen this way; the rest stay in arrival order.
"""
import collections

from kvpolicy.sched_api import SchedPolicy as Base


class SchedPolicy(Base):
    def __init__(self, prior_ms=1000.0, deadline_ms=12000.0, window_ms=20000.0,
                 rate_safety=0.8, min_rate=0.5, front=8, **params):
        self.prior = float(prior_ms)
        self.deadline = float(deadline_ms)
        self.window = float(window_ms)
        self.safety = float(rate_safety)
        self.min_rate = float(min_rate) / 1000.0
        self.front = int(front)
        self.sess = {}      # session -> [current request, last seen ms, predicted ms, gaps]
        self.prev = set()
        self.admits = collections.deque()
        self.calls = 0
        self.jumps = 0

    def order(self, waiting, running, now):
        self.calls += 1
        n = len(waiting)
        cur = set()
        sess = self.sess
        size = []
        for w in waiting:
            cur.add(w.request)
            s = sess.get(w.session)
            if s is None:
                s = [w.request, now, self.prior, 0]
                sess[w.session] = s
            elif s[0] != w.request:
                gap = w.first_seen - s[1]
                if gap > 0:
                    s[2] = gap if s[3] == 0 else 0.5 * (s[2] + gap)
                    s[3] += 1
                s[0] = w.request
            s[1] = now
            size.append(s[2])
        adm = self.admits
        for _ in range(len(self.prev - cur)):
            adm.append(now)
        self.prev = cur
        while adm and adm[0] < now - self.window:
            adm.popleft()
        if n < 2:
            return list(range(n))

        rate = max(len(adm) / self.window * self.safety, self.min_rate)
        step = 1.0 / rate
        # Arrival order; slack of the request at position k if admitted (k + 1)-th.
        fifo = sorted(range(n), key=lambda i: (waiting[i].first_seen, i))
        due = [waiting[i].first_seen + self.deadline - now for i in fifo]
        out = []
        for p in range(min(self.front, n)):
            # Slack of fifo[j] if admitted (p + j + 1)-th from now.
            best = 0
            lo = float("inf")
            for j in range(len(fifo)):
                if j > 0 and lo < step:
                    break
                if size[fifo[j]] < size[fifo[best]]:
                    best = j
                sl = due[j] - (p + j + 1) * step
                if sl < lo:
                    lo = sl
            if best:
                self.jumps += 1
            out.append(fifo.pop(best))
            del due[best]
            if not fifo:
                break
        return out + fifo

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.sess), "jumps": self.jumps}
