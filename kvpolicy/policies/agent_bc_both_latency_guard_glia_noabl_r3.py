"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by
idle time, where blocks of sessions that already came back, and blocks that
were reused, count as more recently used than they are.
Admission: shortest remaining prompt first, with aging so long-waiting
requests are not starved; requests past WAIT_CAP go first in arrival order.
Admission control keeps RESERVE blocks free for decode growth."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGING = 0.1        # tokens of priority gained per ms waited
WAIT_CAP = 50000.0 # ms: beyond this, requests go first in arrival order
CAP_USES_RESERVE = False # capped requests may be admitted into the reserve
RETURN_BONUS = 60000.0  # ms: session already sent >= 2 requests
HIT_BONUS = 60000.0 # ms: block was reused at least once
RESERVE = 600      # blocks kept free for decode growth of running requests
USE_RESIDENT = True  # rank by prompt minus the session's resident prompt tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> resident prompt blocks
        self.sess_last_req = {}
        self.sess_nreq = defaultdict(int)
        self.resident = 0
        self.n_capped = 0
        self.n_stall = 0
        self.n_stall_fit0 = 0
        self.wq_seen = {}
        self.sess_turns = {}
        self.waits = {"all": [], "long_t1": [], "t2": [], "t6_20": []}

    # ---- cache ----
    def on_cached(self, block, now):
        self.resident += 1
        s = block.session
        if s is None:
            return
        if self.sess_last_req.get(s) != block.request:
            self.sess_last_req[s] = block.request
            self.sess_nreq[s] += 1
        if not block.is_output:
            self.sess_blocks[s] += 1

    def on_idle(self, block, now):
        if block.is_output:
            key = now - 1e12
        else:
            key = now
            if block.hits:
                key += HIT_BONUS
            if self.sess_nreq.get(block.session, 0) >= 2:
                key += RETURN_BONUS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.resident -= 1
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def _remaining(self, w):
        if not USE_RESIDENT or w.session is None:
            return w.prompt_tokens
        cached = self.sess_blocks.get(w.session, 0) * self.block_size
        return w.prompt_tokens - min(cached, w.prompt_tokens)

    def order(self, waiting, running, now):
        if not waiting:
            return []
        capped, rest = [], []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited > WAIT_CAP:
                capped.append(i)
                continue
            rest.append((self._remaining(w) - AGING * waited, i))
        rest.sort()
        if capped:
            self.n_capped += 1
        ranked = capped + [i for _, i in rest]
        # Admission control: keep RESERVE blocks for running requests' decode
        # growth, so admissions do not force preemptions later.
        room = self.capacity_blocks - RESERVE - (self.resident - len(self.idle))
        bs = self.block_size
        ncap = len(capped)
        out = []
        for k, i in enumerate(ranked):
            w = waiting[i]
            cached = self.sess_blocks.get(w.session, 0) * bs if w.session is not None else 0
            need = (w.prompt_tokens - min(cached, w.prompt_tokens)) // bs + 1
            # A capped request may also use the reserve.
            lim = room + RESERVE if (CAP_USES_RESERVE and k < ncap) else room
            if need > lim and (out or running):
                if not out:
                    self.n_stall += 1
                    if need <= room + RESERVE:
                        self.n_stall_fit0 += 1
                break
            room -= need
            out.append(i)
        self._track(waiting, out, now)
        return out

    def _track(self, waiting, out, now):
        # Queue wait per class, measured when a request leaves the queue.
        seen, cur = self.wq_seen, set()
        for w in waiting:
            r = w.request
            cur.add(r)
            if r not in seen:
                s = w.session
                t = 1
                if s is not None:
                    t = self.sess_turns[s] = self.sess_turns.get(s, 0) + 1
                seen[r] = (w.first_seen, w.prompt_tokens, t)
        for r in list(seen):
            if r not in cur:
                fs, p, t = seen.pop(r)
                wait = now - fs
                self.waits["all"].append(wait)
                if t == 1 and p >= 4096:
                    self.waits["long_t1"].append(wait)
                elif t == 2:
                    self.waits["t2"].append(wait)
                elif 6 <= t <= 20:
                    self.waits["t6_20"].append(wait)

    @staticmethod
    def _q(v):
        if not v:
            return {"n": 0}
        v = sorted(v)
        n = len(v)
        return {"n": n, "p50": int(v[n // 2]), "p90": int(v[int(n * 0.9)]),
                "p99": int(v[min(n - 1, int(n * 0.99))]), "max": int(v[-1])}

    def stats(self):
        return {
            "passes_with_capped": self.n_capped,
            "passes_nothing_admitted": self.n_stall,
            "stall_fits_no_reserve": self.n_stall_fit0,
            "queue_wait": {k: self._q(v) for k, v in self.waits.items()},
            "sessions": len(self.sess_nreq),
            "sessions_ge2": sum(1 for v in self.sess_nreq.values() if v >= 2),
        }
