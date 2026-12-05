"""Joint policy: value-weighted LRU eviction + predicted-shortest-first admission.

Eviction ranks a block, when it turns idle, by a virtual time: the time it
turned idle plus a credit for how likely it is to be reused. Generated-token
blocks are never reused, so they go first.

Admission orders the queue by predicted service time minus a credit for time
waited. Output length is predicted from the session's previous turn when there
is one, otherwise from the running mean for the prompt's length bucket.
"""
import heapq
from bisect import bisect_right
from collections import defaultdict

from kvpolicy.api import Policy as Base

MULTI_CREDIT = 60000.0   # ms: session already has >= 2 turns
HIT_CREDIT = 40000.0     # ms: block was reused at least once (shared prefix)

MS_PER_OUT_BLOCK = 320.0  # 16 tokens at ~20 ms per token
MS_PER_PREFILL_TOKEN = 0.5
AGE = 0.0          # ms of predicted service forgiven per ms waited
STARVE_MS = 60000.0       # past this wait, admit in arrival order ahead of everyone
PREV_W, PREV_B = 0.9, 2.0  # follow-up output ~ PREV_W * previous output + PREV_B (blocks)
PROMPT_EDGES = [128, 256, 384, 512, 768, 1024, 1536]
PRIOR_OUT, PRIOR_N = 14.0, 5.0

class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}       # id -> stamp of live heap entry
        self.seq = 0
        self.turns = defaultdict(int)   # session -> requests seen
        self.last_req = {}              # session -> its previous request
        self.outb = defaultdict(int)    # request -> output blocks generated
        self.sess_live = defaultdict(int)  # session -> cached prompt blocks
        self.pred = {}                  # request -> predicted output blocks
        self.pending = {}               # request -> prompt bucket, until it finishes
        self.sess_of = {}               # idle prompt block id -> session
        self.waiting_sessions = set()   # sessions with a request in the queue
        nb = len(PROMPT_EDGES) + 1
        self.bsum = [PRIOR_OUT * PRIOR_N] * nb
        self.bcnt = [PRIOR_N] * nb

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        k = now
        if self.turns.get(block.session, 0) >= 2:
            k += MULTI_CREDIT
        if block.hits:
            k += HIT_CREDIT
        # tail before head within the same moment
        return k - block.depth * 1e-3

    def on_cached(self, block, now):
        if block.is_output:
            self.outb[block.request] += 1
        else:
            self.sess_live[block.session] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if not block.is_output:
            self.sess_of[block.id] = block.session
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))
        # the request is finished once its blocks go idle: learn its output length
        r = block.request
        p = self.pending.pop(r, None)
        if p is not None:
            self.bsum[p] += self.outb.get(r, 0)
            self.bcnt[p] += 1

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.sess_live[block.session] -= 1
            self.sess_of.pop(block.id, None)

    def select_victims(self, n, now):
        # blocks of a session with a request in the queue are about to be
        # reused: skip them, and fall back to them only if nothing else is left
        victims, heap, idle, wait = [], self.heap, self.idle, self.waiting_sessions
        kept = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) != stamp:
                continue
            if self.sess_of.get(bid) in wait:
                kept.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        for e in kept:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def _predict(self, w):
        s = w.session
        prev = self.last_req.get(s)
        self.last_req[s] = w.request
        self.turns[s] += 1
        if prev is not None:
            return PREV_W * self.outb.get(prev, 0) + PREV_B
        b = bisect_right(PROMPT_EDGES, w.prompt_tokens - 1)
        self.pending[w.request] = b
        return self.bsum[b] / self.bcnt[b]

    def order(self, waiting, running, now):
        pred = self.pred
        for w in waiting:
            if w.request not in pred:
                pred[w.request] = self._predict(w)
        self.waiting_sessions = {w.session for w in waiting if self.turns[w.session] >= 2}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        live, bs = self.sess_live, self.block_size

        def score(i):
            w = waiting[i]
            waited = now - w.first_seen
            if w.preempted or waited > STARVE_MS:
                return -1e18 - waited
            uncached = w.prompt_tokens - min(w.prompt_tokens, live.get(w.session, 0) * bs)
            svc = pred[w.request] * MS_PER_OUT_BLOCK + uncached * MS_PER_PREFILL_TOKEN
            return svc - AGE * waited
        return sorted(range(len(waiting)), key=score)
