"""Joint policy: reuse-probability eviction plus first come first served admission.

Eviction: generated-token blocks go first (never reused). A prompt block is
ranked by when it turned idle plus WEIGHT_MS times an estimate of the chance
it is reused, so likely-reused blocks are kept longer:
- a session that has sent two or more requests usually sends another;
- after a session's first request, the chance it returns depends strongly on
  that request's prompt length and how much it generated (short prompts with
  long answers return, long prompts almost never do). This chance is learned
  online per (prompt length, output length) bucket, starting from a prior;
- blocks other requests have hit are shared prefixes and are kept longer.
Blocks of a session with a request in the waiting queue are evicted last.
"""
import heapq

from kvpolicy.api import Policy as Base

WEIGHT_MS = 200000.0        # bonus for a block certain to be reused
P_MULTI = 0.7               # chance a session with >= 2 requests sends another
P_HIT = 0.2                 # added per earlier hit (shared prefix), up to 3 hits
PRIOR_N = 20.0              # weight of the prior in the learned return rates
# prior chance a session returns after its first request, by
# (prompt < 512, 512-1k, 1k-2k, 2k+) x (output blocks < 8, < 16, 16+)
PRIOR = ((0.08, 0.2, 0.3), (0.01, 0.015, 0.02), (0.01, 0.03, 0.04), (0.01, 0.01, 0.01))


def _bucket(prompt_tokens, out_blocks):
    p = 0 if prompt_tokens < 512 else 1 if prompt_tokens < 1024 else 2 if prompt_tokens < 2048 else 3
    o = 0 if out_blocks < 8 else 1 if out_blocks < 16 else 2
    return p * 3 + o


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> (stamp, session) of the live heap entry
        self.seq = 0
        self.session_reqs = {}   # session -> [first request, number of requests]
        self.prompt = {}         # request -> prompt tokens
        self.out_blocks = {}     # request -> output blocks generated
        self.req_bucket = {}     # first request of a session -> its bucket
        self.n = [0] * 12        # first requests per bucket
        self.back = [0] * 12     # ... whose session sent another request
        self.pending = set()     # sessions with a request in the waiting queue
        self.diag, self.dcls = {}, {}

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] = self.out_blocks.get(block.request, 0) + 1

    def _p_reuse(self, block):
        s = self.session_reqs.get(block.session) if block.session is not None else None
        if s is not None and s[1] >= 2:
            p = P_MULTI
        else:
            r = block.request
            b = self.req_bucket.get(r)
            if b is None:
                b = _bucket(self.prompt.get(r, 1024), self.out_blocks.get(r, 0))
                if s is not None and s[0] == r:
                    self.req_bucket[r] = b
                    self.n[b] += 1
            prior = PRIOR[b // 3][b % 3]
            p = (self.back[b] + PRIOR_N * prior) / (self.n[b] + PRIOR_N)
        if block.hits:
            p += P_HIT * min(block.hits, 3)
        return p

    def on_idle(self, block, now):
        if block.is_output:
            k = -1e15 + now
        else:
            p = self._p_reuse(block)
            s = self.session_reqs.get(block.session) if block.session is not None else None
            multi = s is not None and s[1] >= 2
            k = now + (40000.0 if multi else 0.0) + (30000.0 if block.hits else 0.0)
            r = block.request
            d = block.depth
            c = ("m" if multi else "b%d" % _bucket(self.prompt.get(r, 1024), self.out_blocks.get(r, 0)),
                 "h" if block.hits else "-", "<8" if d < 8 else "<32" if d < 32 else "32+")
            self.dcls[block.id] = c
            a = self.diag.setdefault(c, [0, 0])
            a[0] += 1
        self.seq += 1
        self.idle[block.id] = (block.stamp, block.session)
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        c = self.dcls.pop(block.id, None)
        if c is not None and was_idle:
            self.diag[c][1] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.dcls.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle, pending = [], self.heap, self.idle, self.pending
        deferred = []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            info = idle.get(bid)
            if info is None or info[0] != stamp:
                continue
            if info[1] is not None and info[1] in pending:
                deferred.append(entry)
                continue
            del idle[bid]
            victims.append(bid)
        for entry in deferred:
            if len(victims) < n:
                del idle[entry[2]]
                victims.append(entry[2])
            else:
                heapq.heappush(heap, entry)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        pending = set()
        prompt, reqs = self.prompt, self.session_reqs
        for w in waiting:
            r = w.request
            if r in prompt:
                if w.session is not None:
                    pending.add(w.session)
                continue
            prompt[r] = w.prompt_tokens
            s = w.session
            if s is None:
                continue
            pending.add(s)
            e = reqs.get(s)
            if e is None:
                reqs[s] = [r, 1]
            else:
                e[1] += 1
                if e[1] == 2:
                    b = self.req_bucket.get(e[0])
                    if b is not None:
                        self.back[b] += 1
        self.pending = pending
        return list(range(len(waiting)))

    def stats(self):
        return {"reuse": {" ".join(c): [a[0], round(a[1] / a[0], 3)] for c, a in sorted(self.diag.items())},
                "return_rate_by_bucket": [[self.n[b], round(self.back[b] / self.n[b], 3) if self.n[b] else None]
                                          for b in range(12)]}
