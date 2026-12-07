"""Joint policy (Submission 9).

Eviction: idle blocks are put in one of four classes, and the lowest class is
evicted first, least recently idle first within a class:
  0 generated-token blocks (never reused)
  1 prompt blocks of a session's first request, never hit
  2 prompt blocks of a session already on its second or later request, never hit
  3 prompt blocks that have been hit (shared prefixes)
Admission: hold admissions while only 1..K-1 slots are free (up to hold_ms),
then shortest predicted output first. Requests with no history get the
mean output length of finished requests; a follow-up gets
mean + slope * (previous turn - mean), with the slope fitted online on
consecutive turns of finished sessions. Requests waiting longer than age_ms,
or preempted, go first in arrival order."""
from itertools import islice

from kvpolicy.api import Policy as Base

MAX_RUNNING = 32


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.classes = [{}, {}, {}, {}]  # each insertion-ordered: oldest idle first
        self.cls = {}                    # block id -> class while idle
        self.age_ms = params.get("age_ms", 10000.0)
        self.batch_k = params.get("batch_k", 3)
        self.hold_ms = params.get("hold_ms", 400.0)
        self.free_since, self.held = None, 0
        # instrumentation (block 3)
        self.prev, self.pass_ms, self.held_ms, self.time_by_run = None, {}, {}, {}
        self.held_short, self.aged_passes = 0, 0
        self.rel = {"k": 0, "guard": 0, "preempt": 0, "free": 0}
        self.pred = {}
        self.session_reqs = {}           # session -> its requests, in order
        self.prev_req = {}               # request -> previous request of its session
        self.out_blocks = {}             # request -> generated blocks so far
        self.done = set()
        # online estimates: finished requests (n, sum) and consecutive pairs
        self.n, self.sy = 0, 0.0
        self.pn, self.px, self.py, self.pxx, self.pxy = 0, 0.0, 0.0, 0.0, 0.0

    def _class(self, block):
        if block.is_output:
            return 0
        if block.hits:
            return 3
        return 2 if len(self.session_reqs.get(block.session, ())) > 1 else 1

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] = self.out_blocks.get(block.request, 0) + 1

    def on_idle(self, block, now):
        c = self._class(block)
        self.cls[block.id] = c
        self.classes[c][block.id] = None
        if c == 0 and block.request not in self.done:
            self._finished(block.request)

    def on_hit(self, block, now, was_idle):
        c = self.cls.pop(block.id, None)
        if c is not None:
            del self.classes[c][block.id]

    def on_evicted(self, block, now):
        c = self.cls.pop(block.id, None)
        if c is not None:
            del self.classes[c][block.id]

    def select_victims(self, n, now):
        v = []
        for d in self.classes:
            v.extend(islice(d, n - len(v)))
            if len(v) >= n:
                break
        return v

    def _finished(self, r):
        self.done.add(r)
        y = self.out_blocks.get(r, 0)
        self.n += 1
        self.sy += y
        p = self.prev_req.get(r)
        if p is not None and p in self.done:
            x = self.out_blocks.get(p, 0)
            self.pn += 1
            self.px += x
            self.py += y
            self.pxx += x * x
            self.pxy += x * y

    def _slope(self):
        n = self.pn
        if n < 30:
            return 0.5
        vx = self.pxx - self.px * self.px / n
        if vx <= 0:
            return 0.5
        return min(1.0, max(0.0, (self.pxy - self.px * self.py / n) / vx))

    # ---- queue ----
    def _measure(self, waiting, running, now):
        # clean pass timing: previous call and this one are consecutive passes
        # when someone from the previous queue is still waiting now
        cur = {w.request: w.prompt_tokens for w in waiting}
        p = self.prev
        if p is not None:
            pnow, pids, prun, pheld = p
            adm = [t for r, t in pids.items() if r not in cur]
            if len(adm) < len(pids):
                dt = now - pnow
                k = min(len(adm), 4)
                tok = sum(adm)
                key = "k%d_r%s_t%s" % (k, "hi" if prun >= 28 else "lo",
                                       "0" if not adm else ("lt1k" if tok < 1024 else ("lt2k" if tok < 2048 else ("lt4k" if tok < 4096 else "ge4k"))))
                c = self.pass_ms.setdefault(key, [0, 0.0])
                c[0] += 1
                c[1] += dt
                if pheld:
                    for r in pids:
                        if r in cur:
                            self.held_ms[r] = self.held_ms.get(r, 0.0) + dt
                # time share by running count (only while a queue exists)
                b = "r32" if prun >= 32 else ("r28" if prun >= 28 else "rlo")
                self.time_by_run[b] = self.time_by_run.get(b, 0.0) + dt
        return cur

    def order(self, waiting, running, now):
        cur = self._measure(waiting, running, now)
        out = self._order(waiting, running, now)
        self.prev = (now, cur, running, not out)
        return out

    def _order(self, waiting, running, now):
        # admitting is expensive per pass, so when only a few slots are free,
        # wait until K are, or until one has been free hold_ms (LEDGER 9-11)
        free = MAX_RUNNING - running
        if free <= 0:
            self.free_since = None
        elif free < self.batch_k and waiting:
            if self.free_since is None:
                self.free_since = now
            if now - self.free_since < self.hold_ms and not waiting[0].preempted:
                self.held += 1
                if free + len(waiting) < self.batch_k:
                    self.held_short += 1
                return []
            self.rel["preempt" if waiting[0].preempted else "guard"] += 1
        elif free >= self.batch_k and waiting:
            self.rel["k" if self.free_since is not None else "free"] += 1
        self.free_since = None
        pred = self.pred
        mean = self.sy / self.n if self.n else 14.0
        slope = None
        for w in waiting:
            if w.request not in pred:
                reqs = self.session_reqs.setdefault(w.session, [])
                if reqs:
                    if slope is None:
                        slope = self._slope()
                    p = reqs[-1]
                    self.prev_req[w.request] = p
                    pred[w.request] = mean + slope * (self.out_blocks.get(p, 0) - mean)
                else:
                    pred[w.request] = mean
                reqs.append(w.request)
        old, rest = [], []
        age = self.age_ms
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > age:
                old.append(i)
            else:
                rest.append(i)
        rest.sort(key=lambda i: pred[waiting[i].request])
        if old:
            self.aged_passes += 1
        return old + rest

    def stats(self):
        hm = sorted(self.held_ms.values())
        q = lambda f: round(hm[min(len(hm) - 1, int(f * len(hm)))]) if hm else 0
        return {
            "pass_ms_clean": {k: [c, round(s / c, 1)] for k, (c, s) in sorted(self.pass_ms.items())},
            "held_requests": len(hm),
            "held_ms_p50_p90_p99_max": [q(0.5), q(0.9), q(0.99), round(hm[-1]) if hm else 0],
            "held_ms_mean": round(sum(hm) / max(1, len(hm)), 1),
            "held_short_passes": self.held_short,
            "releases": self.rel,
            "aged_passes": self.aged_passes,
            "queue_time_by_running_s": {k: round(v / 1000, 1) for k, v in self.time_by_run.items()},
            "held_passes": self.held,
            "finished": self.n,
            "mean_out": round(self.sy / max(1, self.n), 2),
            "pairs": self.pn,
            "slope": round(self._slope(), 3),
        }
