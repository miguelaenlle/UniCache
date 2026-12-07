"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks in
least recently used order with a bonus for blocks that have been hit before,
skipping blocks of sessions that have a request waiting in the queue (that
request is about to reuse them).

Admission: the server is bound by decode (slots and KV held while
generating), so requests expected to generate less go first. The expected
output length is learned online: a mean per prompt-length bin, blended with
the session's previous output. A request that has waited longer than CAP
falls back to arrival order, which bounds the tail."""
import heapq
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

NBINS = 41  # prompt length bins of 128 tokens, the last one open-ended
# prior mean generated tokens per bin (measured on this workload; refined online)
PRIOR = [10261, 11628, 6742, 7822, 7092, 4468, 5392, 3549, 3426, 2519, 2306,
         1310, 1919, 2280, 1685, 2192, 2004, 2555, 2454, 3392, 3170, 1842,
         1961, 2678, 1977, 3137, 3215, 2409, 1783, 1669, 2373, 1716, 3929,
         2867, 1624, 1802, 1648, 1060, 1878, 2259, 1602]
PRIOR_WEIGHT = 20


class Policy(Base):
    HIT_BONUS = 60000.0   # ms of extra life per earlier hit
    HIT_CAP = 4
    DELAY = 3000000.0  # ms of queue position per REF generated tokens
    REF = 8000.0
    CAP = 900000.0     # ms waited after which arrival order applies
    FRAC = 1e9         # largest offset, as a share of the longest current wait       # ms waited after which arrival order applies
    SESS_W = 0.8       # weight of the session's previous output

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}        # idle output blocks, oldest first
        self.idle = {}       # idle prompt block id -> stamp of its heap entry
        self.heap = []
        self.seq = 0
        self.sess_of = {}    # prompt block id -> session
        self.waiting_sessions = set()
        # output length model
        self.bsum = [p * PRIOR_WEIGHT for p in PRIOR]
        self.bcnt = [PRIOR_WEIGHT] * NBINS
        self.pending = {}    # request -> (prompt tokens, session), seen waiting
        self.last_out = {}   # session -> generated tokens of its last request
        self.learned = 0
        self.protect_used = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_of[block.id] = block.session

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            info = self.pending.pop(block.request, None)
            if info is not None:  # first output block to turn idle: the deepest
                o = (block.depth + 1) * self.block_size - info[0]
                if o > 0:
                    b = min(info[0] // 128, NBINS - 1)
                    self.bsum[b] += o
                    self.bcnt[b] += 1
                    s = info[1]
                    if s is not None:  # moving average of the session's outputs
                        prev = self.last_out.get(s)
                        self.last_out[s] = o if prev is None else 0.5 * (prev + o)
                    self.learned += 1
        else:
            self.seq += 1
            self.idle[block.id] = block.stamp
            k = now + self.HIT_BONUS * min(block.hits, self.HIT_CAP)
            heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)
        self.sess_of.pop(block.id, None)

    def select_victims(self, n, now):
        victims = list(islice(self.out, n))
        if len(victims) >= n:
            return victims
        ws, so = self.waiting_sessions, self.sess_of
        heap, idle = self.heap, self.idle
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if ws and so.get(bid) in ws:
                held.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        for e in held:
            if len(victims) < n:
                self.protect_used += 1
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def expected_output(self, p, session):
        b = min(p // 128, NBINS - 1)
        m = self.bsum[b] / self.bcnt[b]
        last = self.last_out.get(session)
        if last is not None:
            m = self.SESS_W * last + (1.0 - self.SESS_W) * m
        return m

    def order(self, waiting, running, now):
        if not waiting:
            self.waiting_sessions = set()
            return []
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        pending = self.pending
        scale = self.DELAY / self.REF
        # a request may be overtaken only by requests that arrived at most
        # FRAC of the current longest wait after it
        oldest = min(w.first_seen for w in waiting)
        lim = self.FRAC * (now - oldest)
        cap = self.CAP
        keys = []
        for i, w in enumerate(waiting):
            if w.request not in pending:
                pending[w.request] = (w.prompt_tokens, w.session)
            if w.preempted:
                k = w.first_seen - 2e11
            elif now - w.first_seen > cap:
                k = w.first_seen - 1e11  # waited too long: plain arrival order
            else:
                d = scale * self.expected_output(w.prompt_tokens, w.session)
                k = w.first_seen + (d if d < lim else lim)
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {
            "learned": self.learned,
            "protect_used": self.protect_used,
            "bin_means": [round(s / c) for s, c in zip(self.bsum, self.bcnt)],
        }
