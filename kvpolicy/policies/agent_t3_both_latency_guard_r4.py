"""Eviction by learned reuse probability; first come first served admission.

Eviction order:
  1. generated-token blocks (never reused here),
  2. orphans: prompt blocks deeper than an evicted block of the same request
     (unreachable by prefix match),
  3. the rest by key = idle_since + HORIZON * p, where p is the observed rate at
     which idle blocks of the same category (prior hits, how many requests the
     session has had, depth) were later hit. Learned online from past events.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HORIZON = 60000.0  # ms of idleness one unit of reuse probability is worth
PRIOR = 10.0       # pseudo-count of the global mean in each prediction cell
CAP_MS = 1e9  # a request waiting this long goes first, in arrival order
MAX_EARLY = 10000.0  # most queueing a request predicted short may skip, ms
MAX_LATE = 6000.0  # most a request predicted long may be held back, ms
K_MS = 150.0 # ms of queueing per token of predicted output


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}
        self.orphans = {}
        self.heap = []
        self.idle = {}      # prompt block id -> stamp
        self.info = {}      # prompt block id -> (request, depth, category)
        self.req_idle = defaultdict(dict)   # request -> {block id: depth}
        self.req_cut = {}   # request -> smallest evicted prompt depth
        self.sess_reqs = defaultdict(set)
        self.n_idle = defaultdict(lambda: 2.0)
        self.n_hit = defaultdict(lambda: 1.0)
        self.seq = 0
        self.req_out = defaultdict(int)   # request -> output blocks so far
        self.sess_out = {}                # session -> last finished turn's output tokens
        self.out_sum = 230.0
        self.out_n = 1
        self.sess_turns = {}              # session -> finished turns
        self.req_feat = {}                # request -> feature when first seen
        self.table = {}                   # feature -> [output token sum, count]

    def category(self, block):
        s = block.session
        nreq = len(self.sess_reqs[s]) if s is not None else 0
        return (min(block.hits, 2), min(nreq, 3), min(block.depth // 32, 2))

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is not None:
            self.sess_reqs[block.session].add(block.request)
        if block.is_output:
            self.req_out[block.request] += 1

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output:
            # output blocks turn idle when their request finishes
            out = self.req_out.pop(block.request, 0) * self.block_size
            if out:
                self.out_sum += out
                self.out_n += 1
                f = self.req_feat.pop(block.request, None)
                if f is not None and f < 16:
                    t = self.table.get(f)
                    if t is None:
                        self.table[f] = [out, 1]
                    else:
                        t[0] += out
                        t[1] += 1
                s = block.session
                if s is not None:
                    self.sess_out[s] = out
                    self.sess_turns[s] = self.sess_turns.get(s, 0) + 1
            self.idle_out[bid] = None
            return
        cut = self.req_cut.get(block.request)
        c = self.category(block)
        self.n_idle[c] += 1
        self.info[bid] = (block.request, block.depth, c)
        if cut is not None and block.depth > cut:
            self.orphans[bid] = None
            return
        p = self.n_hit[c] / self.n_idle[c]
        self.seq += 1
        self.idle[bid] = block.stamp
        self.req_idle[block.request][bid] = block.depth
        heapq.heappush(self.heap, (now + HORIZON * p, -block.depth, self.seq, bid, block.stamp))

    def _drop(self, bid):
        self.idle.pop(bid, None)
        self.idle_out.pop(bid, None)
        self.orphans.pop(bid, None)
        inf = self.info.get(bid)
        if inf is not None:
            d = self.req_idle.get(inf[0])
            if d is not None:
                d.pop(bid, None)
                if not d:
                    del self.req_idle[inf[0]]
        return inf

    def on_hit(self, block, now, was_idle):
        inf = self._drop(block.id)
        if was_idle and inf is not None:
            self.n_hit[inf[2]] += 1
        self.info.pop(block.id, None)

    def on_evicted(self, block, now):
        self._drop(block.id)
        self.info.pop(block.id, None)
        if not block.is_output:
            r = block.request
            cut = self.req_cut.get(r)
            if cut is None or block.depth < cut:
                self.req_cut[r] = block.depth
            d = self.req_idle.get(r)
            if d:
                for bid, depth in list(d.items()):
                    if depth > block.depth:
                        del d[bid]
                        self.idle.pop(bid, None)
                        self.orphans[bid] = None

    def select_victims(self, n, now):
        victims = []
        for src in (self.idle_out, self.orphans):
            for bid in src:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def feature(self, w):
        """A follow-up turn is predicted by its session's last output; a first
        turn by the learned mean output of first turns of similar length."""
        s = w.session
        prev = self.sess_out.get(s) if s is not None else None
        if prev is not None:
            return prev
        return min(w.prompt_tokens // 512, 3)

    def predict(self, f, mean):
        if f >= 16:
            return f
        t = self.table.get(f)
        if t is None:
            return mean
        return (t[0] + PRIOR * mean) / (t[1] + PRIOR)

    def order(self, waiting, running, now):
        feats = self.req_feat
        for w in waiting:
            if w.request not in feats:
                feats[w.request] = self.feature(w)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        mean = self.out_sum / self.out_n
        keys = []
        for i, w in enumerate(waiting):
            pred = self.predict(feats[w.request], mean)
            k = w.first_seen + min(MAX_LATE, max(-MAX_EARLY, K_MS * (pred - mean)))
            if w.preempted or now - w.first_seen > CAP_MS:
                k -= 1e9
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        mean = self.out_sum / self.out_n
        return {str(f): [t[1], round(t[0] / t[1])] for f, t in sorted(self.table.items())}
