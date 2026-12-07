"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks of
single-turn sessions that were never shared, then the rest; least recently used
within each class. Prompt blocks of sessions with a request waiting are kept
while anything else can go.

Admission: shortest expected job first. Job size is dominated by decode, and
output length depends strongly on prompt length (short prompts generate the
most), so each request is ranked by the mean output length learned online for
its prompt-length bucket, plus a small charge for its prefill.

Tail guard: each request should start within D of arriving. With slots opening
at the measured admission rate, if the k-th oldest request would miss that,
the oldest k go first. A small share of requests (the longest expected jobs,
at most sac_frac of those seen) is given up on instead and runs last; that
frees the most capacity for everyone else while the 99th percentile holds.
"""
import heapq
from collections import deque

from kvpolicy.api import Policy as Base

# prompt-length bucket edges (tokens) and prior mean output tokens per bucket
EDGES = (256, 512, 1024, 2048, 4096, 8192, 16384)
PRIOR = (8300.0, 8300.0, 3200.0, 3200.0, 2000.0, 1700.0, 1650.0, 1650.0)
PRIOR_W = 20.0


def bucket(pt):
    b = 0
    for e in EDGES:
        if pt < e:
            return b
        b += 1
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        # eviction
        self.heap = []
        self.idle = {}        # idle block -> stamp of its live heap entry
        self.seq = 0
        self.bsess = {}       # idle prompt block -> session
        self.wsess = set()    # sessions with a request waiting
        self.slast = {}       # session -> last request that cached a prompt block
        self.sturns = {}      # session -> requests seen
        # output-length model
        self.outn = {}        # request -> output blocks seen
        self.reqb = {}        # request -> prompt bucket (until its output is recorded)
        self.osum = [p * PRIOR_W for p in PRIOR]
        self.ocnt = [PRIOR_W] * len(PRIOR)
        self.nseen = 0
        # admission
        self.pw = params.get("pw", 0.6)            # output tokens charged per prompt token
        self.D = params.get("D", 1050000.0)        # target start deadline, ms
        self.safety = params.get("safety", 1.3)
        self.W = params.get("W", 300000.0)         # admission-rate window, ms
        self.sac_frac = params.get("sac_frac", 0.016)
        self.sac_out = params.get("sac_out", 6000.0)
        self.sac = set()      # requests given up on for the tail: run last
        self.adm = deque()    # recent admission times
        self.prev = set()
        self.t0 = None

    # ---- cache ----
    def on_cached(self, block, now):
        r = block.request
        if block.is_output:
            self.outn[r] = self.outn.get(r, 0) + 1
        else:
            s = block.session
            if self.slast.get(s) != r:
                self.slast[s] = r
                self.sturns[s] = self.sturns.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            r = block.request
            b = self.reqb.pop(r, None)
            if b is not None:
                self.osum[b] += self.outn.pop(r, 0) * self.block_size
                self.ocnt[b] += 1
            c = 0
        elif block.hits == 0 and self.sturns.get(block.session, 1) < 2:
            c = 1
        else:
            c = 2
        if c:
            self.bsess[block.id] = block.session
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (c, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.bsess.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle, bsess, wsess = [], self.heap, self.idle, self.bsess, self.wsess
        skipped = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if e[0] > 0 and bsess.get(bid) in wsess:
                    skipped.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        for e in skipped:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.wsess = {w.session for w in waiting if w.session is not None}
        reqb = self.reqb
        if len(waiting) < 2:
            for w in waiting:
                if w.request not in reqb and not w.preempted:
                    reqb[w.request] = bucket(w.prompt_tokens)
                    self.nseen += 1
            return list(range(len(waiting)))

        # admission rate over the recent window (admissions per ms)
        cur = {w.request for w in waiting}
        adm = self.adm
        for _ in range(len(self.prev - cur)):
            adm.append(now)
        self.prev = cur
        W = self.W
        while adm and adm[0] < now - W:
            adm.popleft()
        if self.t0 is None:
            self.t0 = now
        span = min(W, now - self.t0)
        mu = len(adm) / span if span > 1000.0 else 0.0

        # slack test: the k-th oldest must start by first_seen + D
        D = self.D
        osum, ocnt, sac = self.osum, self.ocnt, self.sac
        byage = sorted(range(len(waiting)), key=lambda i: waiting[i].first_seen)
        m = -1
        if mu > 0:
            gap = self.safety / mu
            kept = []
            for i in byage:
                w = waiting[i]
                if w.request in sac:
                    continue
                if w.first_seen + D - now < (len(kept) + 1) * gap:
                    b = bucket(w.prompt_tokens)
                    if (not w.preempted and osum[b] / ocnt[b] >= self.sac_out
                            and len(sac) < self.sac_frac * self.nseen):
                        sac.add(w.request)
                        continue
                    m = len(kept)
                kept.append(i)
            byage = kept
        elif byage and now - waiting[byage[0]].first_seen > D:
            m = 0
        urgent = byage[:m + 1]
        used = set(urgent)

        # everything else: preempted first, then shortest expected job
        pw = self.pw
        pre, rest = [], []
        for i, w in enumerate(waiting):
            b = bucket(w.prompt_tokens)
            if w.request not in reqb and not w.preempted:
                reqb[w.request] = b
                self.nseen += 1
            if i in used:
                continue
            if w.preempted:
                pre.append(i)
            else:
                key = osum[b] / ocnt[b] + pw * w.prompt_tokens
                if w.request in sac:
                    key += 1e9
                rest.append((key, i))
        rest.sort()
        return pre + urgent + [i for _, i in rest]

    def stats(self):
        return {"mean_out_by_bucket": [round(s / c) for s, c in zip(self.osum, self.ocnt)],
                "n_sac": len(self.sac), "n_req": self.nseen}
