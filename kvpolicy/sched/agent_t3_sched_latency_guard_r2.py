"""Most uncached work first, guarded by a virtual first-come-first-served clock.

Priority: a request whose session was seen before probably finds its earlier
prompt cached, so its work is the prompt minus that earlier prompt; otherwise
the whole prompt. More uncached work goes first (measured: it lowers mean
latency on this workload; warm follow-ups are cheap to delay).

Tail guard: when a request first appears, the number of requests already
waiting is how many admissions it would wait for under FCFS. Counting
admissions gives the time its FCFS turn comes, hence its FCFS wait `fw`.
A request becomes overdue once it has waited max(B, fw + SLACK), and overdue
requests go first in arrival order. B is FRAC of the running p99 of `fw`, so
requests whose FCFS wait is short may be delayed up to B (still below the
tail), while tail requests are held near their FCFS time.
"""
from bisect import insort, bisect_left
from collections import deque
from heapq import heappush, heappop
from kvpolicy.sched_api import SchedPolicy as Base

FRAC = 1.04       # B as a fraction of the FCFS-wait p99 estimate
SLACK_MS = 300.0    # allowed delay past the FCFS turn for tail requests
WINDOW = 4000       # FCFS waits kept for the p99 estimate
MIN_SAMPLES = 100
FLOOR_MS = 10000.0  # bound never below this
LEAD = 1.04        # weight of the queue-length / admission-rate wait estimate


class SchedPolicy(Base):
    def __init__(self, **params):
        self.sess = {}       # session -> (request, its prompt, previous request's prompt)
        self.prev = set()
        self.adm = 0         # admissions so far
        self.target = {}     # request -> admission count at which its FCFS turn comes
        self.first = {}      # request -> first_seen
        self.fw = {}         # request -> FCFS wait (ms), once its turn has come
        self.early = []      # heap of (target, first_seen): admitted before their turn
        self.win = deque()
        self.sorted = []
        self.overdue = 0
        self.calls = 0
        self.last_now = None
        self.sat_ms = 0.0
        self.sat_adm = 0
        self.trace = []

    def _add(self, f):
        self.win.append(f)
        insort(self.sorted, f)
        if len(self.win) > WINDOW:
            del self.sorted[bisect_left(self.sorted, self.win.popleft())]

    def _p99(self):
        n = len(self.sorted)
        if n < MIN_SAMPLES:
            return 0.0
        return self.sorted[min(n - 1, int(0.99 * n))]

    def order(self, waiting, running, now):
        target, first, fw, sess = self.target, self.first, self.fw, self.sess
        cur = set()
        for w in waiting:
            cur.add(w.request)
        gone = self.prev - cur
        self.adm += len(gone)
        for r in gone:
            t = target.pop(r, None)
            fs = first.pop(r, now)
            if fw.pop(r, None) is None and t is not None:
                heappush(self.early, (t, fs))
        self.prev = cur
        while self.early and self.early[0][0] <= self.adm:
            self._add(now - heappop(self.early)[1])

        known = sum(1 for w in waiting if w.request in target)
        new_i = 0
        for w in waiting:
            r = w.request
            if r not in target:
                target[r] = self.adm + known + new_i
                first[r] = w.first_seen
                new_i += 1
            if r not in fw and self.adm >= target[r]:
                f = now - w.first_seen
                fw[r] = f
                self._add(f)

        # Admission rate while the server is full; queue / rate leads the measured waits.
        if self.last_now is not None and running >= 32 and waiting:
            self.sat_ms += now - self.last_now
            self.sat_adm += len(gone)
        self.last_now = now
        lead = 0.0
        if self.sat_adm >= MIN_SAMPLES:
            lead = LEAD * len(waiting) * self.sat_ms / self.sat_adm
        B = max(FRAC * self._p99(), lead, FLOOR_MS)
        self.calls += 1
        if self.calls % 500 == 0:
            self.trace.append((round(now / 1000), round(B), round(lead), len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            turn = 1
            if s is not None:
                p = sess.get(s)
                if p is None:
                    p = (w.request, w.prompt_tokens, 0, 1)
                elif p[0] != w.request:
                    p = (w.request, w.prompt_tokens, p[1], p[3] + 1)
                sess[s] = p
                turn = p[3]
            f = fw.get(w.request)
            if f is not None and now - w.first_seen > max(B, f + SLACK_MS):
                keys.append((0, w.first_seen, 0, i))
                self.overdue += 1
            else:
                keys.append((1, turn > 1, -w.prompt_tokens, i))
        keys.sort()
        return [k[-1] for k in keys]

    def stats(self):
        return {"fcfs_wait_p99_est": round(self._p99()), "admissions": self.adm,
                "overdue_slots": self.overdue, "trace": self.trace}
