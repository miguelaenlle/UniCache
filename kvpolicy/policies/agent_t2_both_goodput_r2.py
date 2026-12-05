"""Joint policy: tiered LRU eviction, deadline-aware admission.

Eviction: generated-token blocks are never reused, so they go first; then
never-hit prompt blocks of sessions that have sent only one request (most such
sessions never come back); then other prompt blocks, least recently used first.

Admission: a request that has already waited past the 2 s first-token target
is lost for goodput, so it goes behind every request that can still make it.
Among the viable ones, cheapest estimated prefill first (prompt minus what the
session probably still has cached), with credit for time already waited."""
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

TTFT_TARGET = 1900.0
MS_PER_TOKEN = 0.1  # rough prefill time per uncached prompt token
HOLD_DOOMED = True  # leave doomed requests out while the batch is busy
DOOMED_MAX_RUNNING = 16  # below this many running requests, doomed ones may join
AGE_W = 1.0  # tokens of prefill credit per ms waited
COLD_TURNS = 1  # sessions with this few requests are unlikely to come back


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # idle output blocks, oldest first
        self.cold = {}       # idle prompt blocks of one-request sessions, never hit
        self.idle = {}       # other idle prompt blocks, oldest first
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.sess_last = {}  # session -> last request id seen
        self.sess_reqs = defaultdict(int)  # session -> requests seen
        self.calls = 0
        self.last_now = None
        self.pass_hist = defaultdict(int)  # pass duration, 10 ms buckets
        self.qlen_hist = defaultdict(int)  # queue length, buckets of 5

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            if self.sess_last.get(s) != block.request:
                self.sess_last[s] = block.request
                self.sess_reqs[s] += 1
            if not block.is_output:
                self.sess_blocks[s] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        elif block.hits == 0 and self.sess_reqs.get(block.session, 0) <= COLD_TURNS:
            self.cold[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            c = self.sess_blocks[block.session] - 1
            if c > 0:
                self.sess_blocks[block.session] = c
            else:
                del self.sess_blocks[block.session]

    def select_victims(self, n, now):
        v = list(islice(self.out_idle, n))
        if len(v) < n:
            v.extend(islice(self.cold, n - len(v)))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        if self.last_now is not None:
            d = now - self.last_now
            self.pass_hist[min(int(d // 10), 20)] += 1
        self.last_now = now
        if waiting:
            self.qlen_hist[min(len(waiting) // 5, 20)] += 1
        bs = self.block_size
        sb = self.sess_blocks
        keys = []
        for i, w in enumerate(waiting):
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(w.prompt_tokens - cached, 0)
            waited = now - w.first_seen
            doomed = waited + MS_PER_TOKEN * cost > TTFT_TARGET
            keys.append((doomed, cost - AGE_W * waited, w.first_seen, i))
        keys.sort()
        if HOLD_DOOMED and running >= DOOMED_MAX_RUNNING:
            return [k[3] for k in keys if not k[0]]
        return [k[3] for k in keys]

    def stats(self):
        h = defaultdict(int)
        for c in self.sess_reqs.values():
            h[min(c, 30)] += 1
        return {"calls": self.calls, "cold_idle": len(self.cold),
                "pass_ms_x10": dict(sorted(self.pass_hist.items())),
                "qlen_x5": dict(sorted(self.qlen_hist.items())),
                "turns_hist": dict(sorted(h.items()))}
