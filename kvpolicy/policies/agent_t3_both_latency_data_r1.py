"""Joint policy: time-shifted LRU eviction, shortest-predicted-output-first admission.

Eviction key = time the block turned idle + a bonus for how likely it is to be
reused; the smallest key goes first. Output blocks are never reused, so they go
first. Prompt blocks of a session that has already sent 2+ requests (p(return)
~0.7, reused even after minutes) and prefix blocks that were already hit get
extra time in the cache; blocks of a session's first request (p(return) ~0.12,
reused within ~30 s if at all) get none.

Admission: the server is slot-bound (32 running) and a request's slot time is
mostly its decode, so admitting short outputs first cuts the mean. Prompt
length does not predict output length here, but a session's previous output
does (correlation ~0.55). First requests all get the same prediction (so they
stay first come, first served among themselves); a returning request is
predicted from its previous output, shrunk toward the mean of returning
requests. Both means are learned online. A small aging term bounds the wait.
"""
import heapq

from kvpolicy.api import Policy as Base

MULTI_BONUS_MS = 120_000.0
HIT_BONUS_MS = (0.0, 60_000.0, 90_000.0)  # by hits: 0, 1, 2+

PRIOR_FIRST = 13.5       # prior mean output blocks of a session's first request
PRIOR_RET = 16.0         # prior mean output blocks of a later request
PRIOR_N = 50             # weight of the priors, in requests
PRED_W = 0.35          # shrinkage of the previous output toward the mean
AGE_BLOCKS_PER_S = 0.02 # predicted blocks forgiven per second waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp of the live heap entry
        self.seq = 0
        self.session_reqs = {}  # session -> set of request ids that cached blocks
        self.out_blocks = {}    # request -> output blocks generated
        self.last_req = {}      # session -> latest request that generated output
        self.kind = {}          # request -> 0 first request, 1 returning (set when queued)
        self.sums = [PRIOR_FIRST * PRIOR_N, PRIOR_RET * PRIOR_N]
        self.counts = [PRIOR_N, PRIOR_N]
        self.queued_sessions = set()  # sessions with a request in the waiting queue

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            reqs = self.session_reqs.get(s)
            if reqs is None:
                reqs = self.session_reqs[s] = set()
            reqs.add(block.request)
        if block.is_output:
            r = block.request
            self.out_blocks[r] = self.out_blocks.get(r, 0) + 1
            if s is not None:
                self.last_req[s] = r

    def key(self, block, now):
        if block.is_output:
            return now - 1e15
        k = now + HIT_BONUS_MS[min(block.hits, 2)]
        s = block.session
        if s is not None and len(self.session_reqs.get(s, ())) >= 2:
            k += MULTI_BONUS_MS
        return k

    def on_idle(self, block, now):
        if block.is_output:
            # the request has finished: learn its output length once
            k = self.kind.pop(block.request, None)
            if k is not None:
                self.sums[k] += self.out_blocks.get(block.request, 0)
                self.counts[k] += 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = None if block.is_output else block.session
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        queued, spared = self.queued_sessions, []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            if idle.get(bid) != stamp:
                continue
            if entry[4] in queued:
                spared.append(entry)  # its session has a request waiting to reuse it
                continue
            del idle[bid]
            victims.append(bid)
        for entry in spared:
            if len(victims) < n:
                del idle[entry[2]]
                victims.append(entry[2])
            else:
                heapq.heappush(heap, entry)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.queued_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        first_mean = self.sums[0] / self.counts[0]
        ret_mean = self.sums[1] / self.counts[1]
        last, outb, kind = self.last_req, self.out_blocks, self.kind
        keys = []
        for i, w in enumerate(waiting):
            prev = last.get(w.session) if w.session is not None else None
            if prev is not None and prev != w.request:
                pred = ret_mean + PRED_W * (outb.get(prev, 0) - ret_mean)
                kind.setdefault(w.request, 1)
            else:
                pred = first_mean
                kind.setdefault(w.request, 0)
            if w.preempted:
                pred -= 1e6
            keys.append((pred - AGE_BLOCKS_PER_S * (now - w.first_seen) / 1000.0, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"mean_out_first": round(self.sums[0] / self.counts[0], 2),"mean_out_first": round(self.sums[0] / self.counts[0], 2),
                "mean_out_returning": round(self.sums[1] / self.counts[1], 2),
                "learned": [c - PRIOR_N for c in self.counts]}
