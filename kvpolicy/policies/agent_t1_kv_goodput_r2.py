"""Output blocks first; then prompt blocks by an estimated "death time" of their
session: the moment, after it went idle, when the session is more likely over
than not. With exponential think times of mean m and a chance p that the
session has another turn, that is idle time + m * ln(p / (1 - p))."""
import heapq
import math

from kvpolicy.api import Policy as Base

BONUS = 30000.0
T1_PENALTY = 1e9  # ms: sessions unlikely to return go ahead of older ones
SHARED_F = 1.0
MIN_REACH = 20
FMIN, FMAX = 0.25, 2.0
GAP_EXP = 0.5
S0 = 128.0  # blocks
PRIOR_GAP = 30000.0  # ms, until the traffic gives a better global mean
PRIOR_N = 2.0
MAX_LOGIT = 4.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.last_req = {}   # session -> last request id
        self.turns = {}      # session -> requests seen
        self.last_end = {}   # session -> last time its blocks went idle
        self.gsum = {}       # session -> sum of think times
        self.gcnt = {}
        self.size = {}       # session -> deepest prompt block index
        self.born = {}       # block id -> its session's turn when it was cached
        self.reach = [0] * 2000  # reach[t] = sessions that reached turn t
        self.all_gsum = 0.0
        self.all_gcnt = 0

    def on_cached(self, block, now):
        s = block.session
        if not block.is_output and block.depth > self.size.get(s, 0):
            self.size[s] = block.depth
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            t = self.turns.get(s, 0) + 1
            self.turns[s] = t
            if t < len(self.reach):
                self.reach[t] += 1
            le = self.last_end.get(s)
            if le is not None:
                g = now - le
                self.gsum[s] = self.gsum.get(s, 0.0) + g
                self.gcnt[s] = self.gcnt.get(s, 0) + 1
                self.all_gsum += g
                self.all_gcnt += 1
        if not block.is_output:
            self.born[block.id] = self.turns[s]

    def key(self, block, now):
        if block.is_output:
            return -1e18
        s = block.session
        t = min(self.turns.get(s, 1), len(self.reach) - 2)
        # Own-session hits are at most one per later turn; any more came from
        # other sessions, so the block is a shared prefix.
        shared = block.hits > self.turns.get(s, 1) - self.born.get(block.id, 1)
        r = self.reach
        # Few sessions have got this far: too little data, assume they go on.
        p = (r[t + 1] + 1.0) / (r[t] + 2.0) if r[t] >= MIN_REACH else 0.9
        logit = math.log(p / (1.0 - p))
        if logit <= 0:
            if shared:
                return now + BONUS * SHARED_F
            return now - T1_PENALTY
        prior = self.all_gsum / self.all_gcnt if self.all_gcnt >= 20 else PRIOR_GAP
        m = (self.gsum.get(s, 0.0) + prior * PRIOR_N) / (self.gcnt.get(s, 0) + PRIOR_N)
        f = min(FMAX, max(FMIN, (self.size.get(s, 0) + 1) / S0 * (prior / m) ** GAP_EXP))
        return now + BONUS * f

    def on_idle(self, block, now):
        self.last_end[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.born.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        r = self.reach
        return {
            "p_continue": {t: round(r[t + 1] / r[t], 3) for t in (1, 2, 3, 5, 10, 20, 50) if r[t]},
            "mean_gap_ms": self.all_gsum / max(1, self.all_gcnt),
        }
