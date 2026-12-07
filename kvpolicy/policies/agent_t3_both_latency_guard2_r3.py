"""Joint policy.

Eviction: output blocks first (never reused), then prompt blocks by the time they
turned idle plus a bonus for blocks likely to be reused: prefixes computed or hit
before (remembered across evictions) and sessions that already came back.

Admission: shortest predicted output first, with aging. A session's earlier outputs
predict its next one; first turns get the prior. While the batch is nearly full,
admission waits until BATCH slots are free so several prefills share one pass.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    B_MULTI = 60000.0   # ms of extra life for blocks of a session seen 2+ times
    B_HIT = 120000.0    # ms per earlier use of the block's prefix (capped)
    HIT_CAP = 4

    BATCH = 3       # admit only once this many slots are free (if the queue is that long)
    MAX_RUN = 32
    PRIOR = 14.0    # mean output blocks per request
    K = 0.5         # prior weight, in requests, against the session's own outputs
    AGE = 0.001     # predicted output blocks forgiven per ms waited

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}      # id -> stamp of live heap entry
        self.seq = 0
        self.turns = {}     # session -> requests seen
        self.seen = set()
        self.freq = {}      # prompt block hash -> times computed or reused
        self.last_req = {}  # session -> request whose output we are counting
        self.last_out = {}  # session -> output blocks of its latest request
        self.sum_out = {}   # session -> output blocks of its earlier requests
        self.n_out = {}

    # ---- cache ----
    def _use(self, h):
        f = self.freq
        f[h] = f.get(h, 0) + 1
        if len(f) > 8 * self.capacity_blocks:  # bound memory: forget one-off prefixes
            self.freq = {k: v for k, v in f.items() if v > 1}

    def on_cached(self, block, now):
        r, s = block.request, block.session
        if not block.is_output:
            self._use(block.hash)
        elif s is not None:
            if self.last_req.get(s) != r:
                if s in self.last_req:
                    self.sum_out[s] = self.sum_out.get(s, 0) + self.last_out[s]
                    self.n_out[s] = self.n_out.get(s, 0) + 1
                self.last_req[s] = r
                self.last_out[s] = 0
            self.last_out[s] += 1
        if r not in self.seen:
            self.seen.add(r)
            if s is not None:
                self.turns[s] = self.turns.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            key = -1e18 + now
        else:
            key = now + self.B_HIT * min(self.freq.get(block.hash, 1) - 1, self.HIT_CAP)
            if block.session is not None and self.turns.get(block.session, 0) >= 2:
                key += self.B_MULTI
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self._use(block.hash)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if 0 < self.MAX_RUN - running < self.BATCH:
            return []  # wait for more free slots so prefills share a pass
        keys = []
        last, sum_out, n_out = self.last_out, self.sum_out, self.n_out
        prior, age, K = self.PRIOR, self.AGE, self.K
        for i, w in enumerate(waiting):
            s = w.session
            p = last.get(s) if s is not None else None
            if p is None:
                pred = prior
            else:  # session's mean output so far, shrunk toward the prior
                pred = (sum_out.get(s, 0) + p + K * prior) / (n_out.get(s, 0) + 1 + K)
            keys.append((pred - age * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]
