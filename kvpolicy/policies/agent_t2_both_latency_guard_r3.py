"""Joint policy.

Eviction: generated-token blocks first; then prompt blocks of sessions that have
had only one turn and were never shared (most sessions never come back); then
everything else. Least recently idle first within each class, tail before head.

Admission: shortest predicted service time first. Predicted output comes from
the session's previous request (strongly correlated), or for a first turn from
an online mean by prompt-length bucket. Requests waiting longer than AGE_MS go
first in arrival order, which bounds the tail of time to first token.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

MODE = "sjf"
SIGN = -1.0
AGE_W = 0.3         # each ms waited cancels this many ms of predicted cost
AGE_MS = 10000.0    # waiting longer than this: arrival order, ahead of the rest
ITL_MS = 22.0        # cost of one generated token
PREFILL_MS = 0.3     # cost of one uncached prompt token
FREE_MARGIN = 0      # blocks kept back from the free-space estimate
PRIOR_N = 20.0      # pseudo-count for the first-turn output priors
# first-turn output blocks by prompt bucket (<512, <2k, <4k, >=4k)
PRIOR_OUT = (13.0, 10.0, 1.0, 0.5)


def bucket(pt):
    return 0 if pt < 512 else 1 if pt < 2048 else 2 if pt < 4096 else 3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> live cached prompt blocks
        self.live = {}           # block id -> session, for counted prompt blocks
        self.turns = defaultdict(int)        # session -> requests seen
        self.seen = set()
        self.req_out = defaultdict(int)      # request -> output blocks cached
        self.sess_prev = {}                  # session -> latest request
        self.first_bucket = {}               # first-turn request -> prompt bucket
        self.f_sum = [p * PRIOR_N for p in PRIOR_OUT]
        self.f_n = [PRIOR_N] * 4
        self.st = defaultdict(int)
        self.n_live = 0
        self.waiting_sess = set()
        self.done = set()
        self.last_out = {}                   # session -> output blocks of last finished request

    def _see(self, req, sess):
        self.seen.add(req)
        if sess is not None:
            self.turns[sess] += 1
            self.sess_prev[sess] = req

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        self.n_live += 1
        if block.request not in self.seen:
            self._see(block.request, s)
        if block.is_output:
            self.req_out[block.request] += 1
        elif s is not None:
            self.live[block.id] = s
            self.sess_blocks[s] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        r = block.request
        if r not in self.done:
            # first idle block of a request: it finished (blocks it merely reused
            # belong to earlier, already finished requests)
            self.done.add(r)
            o = self.req_out.pop(r, 0)
            if block.session is not None:
                self.last_out[block.session] = o
            b = self.first_bucket.pop(r, None)
            if b is not None:
                self.f_sum[b] += o
                self.f_n[b] += 1
        if block.is_output:
            cls = 0
        elif block.hits == 0 and self.turns.get(block.session, 0) <= 1:
            cls = 1
        else:
            cls = 2
        heapq.heappush(self.heap, ((cls, now, -block.depth), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.n_live -= 1
        s = self.live.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        pinned, deferred, live = self.waiting_sess, [], self.live
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if pinned and live.get(bid) in pinned:
                    deferred.append(e)  # a waiting request is about to reuse it
                    continue
                del idle[bid]
                victims.append(bid)
        if len(victims) < n:
            # not enough elsewhere: take deferred ones, deepest first
            deferred.sort(key=lambda e: e[0][2])
            for e in deferred:
                if len(victims) >= n:
                    break
                del idle[e[2]]
                victims.append(e[2])
        for e in deferred:
            if e[2] in idle:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        seen = self.seen
        for w in waiting:
            if w.request not in seen:
                s = w.session
                prev = self.sess_prev.get(s) if s is not None else None
                self._see(w.request, s)
                if prev is None:
                    self.first_bucket[w.request] = bucket(w.prompt_tokens)
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if waiting:
            st = self.st
            st["run_" + ("32" if running >= 32 else "24-31" if running >= 24 else "lt24")] += 1
            st["q_sum"] += len(waiting)
            st["q_n"] += 1
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        # FIFO, but requests that will not fit the estimated free space go to the
        # back instead of blocking everyone behind them. Hit idle blocks also
        # leave the evictable pool, so a request needs its whole prompt.
        bs = self.block_size
        avail = self.capacity_blocks - (self.n_live - len(self.idle)) - FREE_MARGIN
        slots = 32 - running
        front, back = [], []
        blocked = False
        for i, w in enumerate(waiting):
            need = (w.prompt_tokens + bs - 1) // bs + 1
            if not blocked and (w.preempted or now - w.first_seen >= AGE_MS):
                front.append(i)
                avail -= need
                slots -= 1
                if avail < 0 or slots < 0:
                    blocked = True
            elif not blocked and need <= avail and slots > 0:
                front.append(i)
                avail -= need
                slots -= 1
            else:
                back.append(i)
        if back:
            self.st["skipped"] += 1
        if MODE == "fifo":
            return front + back
        sb, last_out = self.sess_blocks, self.last_out
        f_sum, f_n = self.f_sum, self.f_n
        old, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen >= AGE_MS:
                old.append((w.first_seen, i))
                continue
            s = w.session
            out = last_out.get(s) if s is not None else None
            if out is None:
                b = bucket(w.prompt_tokens)
                out = f_sum[b] / f_n[b]
            cached = sb.get(s, 0) * bs if s is not None else 0
            miss = max(0, w.prompt_tokens - cached)
            rest.append((SIGN * ((out * bs + 8) * ITL_MS + miss * PREFILL_MS)
                         - AGE_W * (now - w.first_seen), w.first_seen, i))
        old.sort()
        rest.sort()
        return [x[-1] for x in old] + [x[-1] for x in rest]

    def stats(self):
        return {**self.st, "first_turn_out_mean": [round(a / b, 2) for a, b in zip(self.f_sum, self.f_n)]}
