"""Output blocks first; then prompt blocks ranked by idle time plus a bonus
for blocks likely to be reused.

- blocks already hit (shared prefixes, earlier turns) get a large bonus;
- blocks of sessions that have sent 2+ requests get a fixed bonus;
- blocks of a session's first request get a bonus scaled by the learned
  probability that such a session sends another request. The predictor is
  keyed on the first request's shape: how many leading blocks it reused
  (which system prompt it started from) and how long the prompt was.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

BONUS_MULTI = 30000.0 # ms: session has sent 2+ requests
BONUS_FIRST = 82000.0 # ms, times P(another request): session's first request
BONUS_HIT = 120000.0     # ms: block has been reused before
BONUS_HIT_HIST = 120000.0 # ms: ... but it is a multi-turn session's own history
SHARED_DEPTH = 16        # blocks shallower than this may be shared prompts
PRIOR_P, PRIOR_N = 0.14, 5.0
GAP_K, GAP_LO, GAP_HI = 3.0, 5000.0, 90000.0  # multi bonus from session's gap


def length_bucket(d):
    return 0 if d < 16 else 1 if d < 32 else 2 if d < 64 else 3 if d < 128 else 4


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_nreq = defaultdict(int)
        self.sess_lastreq = {}
        self.first_shape = {}   # session -> [first new depth, max depth] of request 1
        self.sess_feat = {}     # session -> feature of its first request
        self.feat_n = defaultdict(int)
        self.feat_c = defaultdict(int)
        self.evict_cls = defaultdict(int)
        self.sess_last_idle = {}
        self.sess_gap = {}      # session -> EMA of idle-to-next-request time

    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        if self.sess_lastreq.get(s) != block.request:
            self.sess_lastreq[s] = block.request
            self.sess_nreq[s] += 1
            if self.sess_nreq[s] == 1:
                self.first_shape[s] = [block.depth, block.depth]
            last = self.sess_last_idle.get(s)
            if last is not None:
                g = now - last
                e = self.sess_gap.get(s)
                self.sess_gap[s] = g if e is None else 0.5 * e + 0.5 * g
            if self.sess_nreq[s] == 2:
                f = self.sess_feat.get(s)
                if f is not None:
                    self.feat_c[f] += 1
                self.first_shape.pop(s, None)
        elif self.sess_nreq[s] == 1:
            sh = self.first_shape[s]
            if block.depth > sh[1]:
                sh[1] = block.depth

    def p_continue(self, s):
        f = self.sess_feat.get(s)
        if f is None:
            sh = self.first_shape[s]
            f = (min(sh[0], 16), length_bucket(sh[1]))
            self.sess_feat[s] = f
            self.feat_n[f] += 1
        return (self.feat_c[f] + PRIOR_P * PRIOR_N) / (self.feat_n[f] + PRIOR_N)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        s = block.session
        nreq = self.sess_nreq[s] if s is not None else 0
        if block.hits > 0:
            if nreq >= 2 and block.depth >= SHARED_DEPTH:
                k += BONUS_HIT_HIST
            else:
                k += BONUS_HIT
        if s is not None:
            if nreq >= 2:
                k += BONUS_MULTI
            elif nreq == 1 and s in self.first_shape:
                k += BONUS_FIRST * self.p_continue(s)
        return k

    def on_idle(self, block, now):
        if block.session is not None:
            self.sess_last_idle[block.session] = now
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        c = "out" if block.is_output else (
            "multi" if self.sess_nreq[block.session] >= 2 else "single")
        self.evict_cls[c + ("_hit" if block.hits else "")] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {
            "evict_cls": dict(self.evict_cls),
            "feat": {str(f): [self.feat_n[f], self.feat_c[f]]
                     for f in sorted(self.feat_n) if self.feat_n[f] >= 5},
        }
