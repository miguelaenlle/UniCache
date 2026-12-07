"""Joint policy: session-aware eviction plus shortest-job-first admission with
aging.

Eviction: output blocks go first (never reused). Prompt blocks are ranked when
they turn idle by idle time plus a bonus for sessions that have come back
before and for blocks that were reused; a request's tail goes before its head.
Blocks of a session that has a request waiting are protected.

Admission: requests are ordered by estimated work: the prompt tokens they must
compute (prompt minus the session's resident prefix) plus the output length
the session's earlier turns produced (counted from their cached output
blocks), minus credit for time waited. Anything waiting longer than a cap goes
first in arrival order, which bounds the tail."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    REPEAT_BONUS = 60000.0   # ms of extra life for sessions seen on >1 request
    LONG_BONUS = 50000.0    # more for sessions seen on 8+ requests
    HIT_BONUS = 2500.0       # ms per past hit (capped)
    AGE_WEIGHT = 2.0         # tokens of credit per ms waited
    WAIT_CAP = 5000.0       # ms after which a request goes first, FCFS
    OUT_W = 0.0             # prompt-token equivalents per expected output token

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live entry
        self.seq = 0
        self.sess_reqs = {}      # session -> set of request ids seen (capped)
        self.sess_depths = {}    # session -> {depth: resident prompt blocks}
        self.block_sess = {}     # id -> (session, depth) for resident prompt blocks
        self.waiting_sess = set()
        self.out_req = {}        # session -> (request, output blocks) of latest turn
        self.out_est = {}        # session -> EWMA of output blocks per turn
        self.out_sum = 0.0
        self.out_n = 0
        self.deferred = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if block.is_output:
            cur = self.out_req.get(s)
            if cur is not None and cur[0] == block.request:
                self.out_req[s] = (cur[0], cur[1] + 1)
            else:
                if cur is not None:
                    self.finish_out(s, cur[1])
                self.out_req[s] = (block.request, 1)
            return
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        if len(reqs) < 8:
            reqs.add(block.request)
        d = self.sess_depths.get(s)
        if d is None:
            d = self.sess_depths[s] = {}
        d[block.depth] = d.get(block.depth, 0) + 1
        self.block_sess[block.id] = (s, block.depth)

    def finish_out(self, s, n):
        p = self.out_est.get(s)
        self.out_est[s] = n if p is None else 0.5 * p + 0.5 * n
        self.out_sum += n
        self.out_n += 1

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now - block.depth * 1e-3
        s = block.session
        nreq = len(self.sess_reqs.get(s, ())) if s is not None else 0
        if block.hits or nreq > 1:
            k += self.REPEAT_BONUS
        if nreq >= 8:
            k += self.LONG_BONUS
        k += self.HIT_BONUS * min(block.hits, 4)
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        sd = self.block_sess.pop(block.id, None)
        if sd is not None:
            d = self.sess_depths.get(sd[0])
            if d is not None:
                c = d.get(sd[1], 0) - 1
                if c <= 0:
                    d.pop(sd[1], None)
                    if not d:
                        del self.sess_depths[sd[0]]
                else:
                    d[sd[1]] = c

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect = self.waiting_sess
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if e[4] is not None and e[4] in protect and e[0] > -1e17:
                held.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n:
            # not enough unprotected blocks: take protected ones, tail first
            held.sort()
            while held and len(victims) < n:
                e = held.pop(0)
                del idle[e[2]]
                victims.append(e[2])
        self.deferred += len(held)
        for e in held:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def cached_tokens(self, s):
        d = self.sess_depths.get(s)
        if not d:
            return 0
        i = 0
        while i in d:
            i += 1
        return i * self.block_size

    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        default_out = self.out_sum / self.out_n if self.out_n else 10.0
        out_est, bs = self.out_est, self.block_size
        old, rest = [], []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if w.preempted or waited >= self.WAIT_CAP:
                old.append(i)
                continue
            s = w.session
            if s is not None:
                todo = max(w.prompt_tokens - self.cached_tokens(s), 16)
                out = out_est.get(s)
                if out is None:
                    cur = self.out_req.get(s)
                    out = cur[1] if cur is not None else default_out
            else:
                todo = w.prompt_tokens
                out = default_out
            score = todo + self.OUT_W * bs * (out + 0.5) - self.AGE_WEIGHT * waited
            rest.append((score, i))
        rest.sort()
        return old + [i for _, i in rest]

    def stats(self):
        return {"deferred": self.deferred, "sessions": len(self.sess_reqs),
                "mean_out_blocks": self.out_sum / max(self.out_n, 1)}
