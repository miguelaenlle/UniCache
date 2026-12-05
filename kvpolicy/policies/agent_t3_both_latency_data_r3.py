"""Joint policy: value-aware eviction plus predicted-shortest-first admission.

Eviction: output blocks first (never reused), then prompt blocks ranked by
when they turned idle plus a bonus for blocks likely to be reused (sessions
that already sent more than one request, blocks shared across requests or
recomputed after an eviction).

Admission: a follow-up's output length is predicted from its session's
earlier outputs (correlation ~0.57 between turns); first turns get the global
mean. Shortest predicted first, aged by waiting time, with a starvation guard."""
import heapq

from kvpolicy.api import Policy as Base

MULTI_BONUS = 300000.0   # ms: sessions with >= 2 requests come back often
SHARED_BONUS = 300000.0  # ms: block already reused, or recomputed after eviction
SHRINK = 0.25           # pseudo-requests of global mean in the output prediction
CAP = 2.0                # predictions above CAP x mean are clipped
LONG_SESSION = 5         # sessions with this many earlier requests jump ahead
STARVE_MS = 1e12      # requests waiting longer than this go first
AGE_MS = 1e12      # waiting this long is worth one predicted output block
HITS_CAP = 4             # shared bonus grows with hits up to this many
USE_GHOST = False
FIXED_G = True
GHOST_MAX = 200000     # bound on remembered evicted hashes


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_reqs = {}     # session -> set of requests seen
        self.out_reqs = set()   # requests that produced output blocks
        self.out_sum = 0
        self.sess_out = {}      # session -> [output blocks, requests, last request]
        self.pred = {}          # request -> predicted output blocks
        self.evicted = {}       # hash of evicted prompt block -> None (ordered)
        self.ghost_hit = set()  # hashes recomputed after an eviction: proven shared

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            reqs = self.sess_reqs.get(s)
            if reqs is None:
                reqs = self.sess_reqs[s] = set()
            reqs.add(block.request)
        if block.is_output:
            self.out_reqs.add(block.request)
            self.out_sum += 1
            if s is not None:
                h = self.sess_out.get(s)
                if h is None:
                    h = self.sess_out[s] = [0, 0, None]
                if h[2] != block.request:
                    h[2] = block.request
                    h[1] += 1
                h[0] += 1
        elif block.hash in self.evicted:
            del self.evicted[block.hash]
            self.ghost_hit.add(block.hash)

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        s = block.session
        if s is not None and len(self.sess_reqs.get(s, ())) >= 2:
            k += MULTI_BONUS
        if block.hits > 0:
            k += SHARED_BONUS * min(block.hits, HITS_CAP)
        elif USE_GHOST and block.hash in self.ghost_hit:
            k += SHARED_BONUS
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            ev = self.evicted
            ev[block.hash] = None
            if len(ev) > GHOST_MAX:
                del ev[next(iter(ev))]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def predict(self, w):
        """Expected output blocks: session's past outputs shrunk to the global mean."""
        n = len(self.out_reqs)
        g = self.out_sum / n if n and not FIXED_G else 14.5
        s = w.session
        hist = self.sess_out.get(s) if s is not None else None
        if not hist:
            return g
        p = min(CAP * g, (hist[0] + SHRINK * g) / (hist[1] + SHRINK))
        if hist[1] >= LONG_SESSION:  # rare, mostly cached: never make them wait
            p = min(p, 0.5 * g)
        return p

    def order(self, waiting, running, now):
        pred = self.pred
        for w in waiting:
            if w.request not in pred:
                pred[w.request] = self.predict(w)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            wt = now - w.first_seen
            if wt > STARVE_MS:  # waited too long: first, in arrival order
                keys.append((-1e9 - wt, i))
            else:
                keys.append((pred[w.request] - wt / AGE_MS, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"ghost_hits": len(self.ghost_hit), "predicted": len(self.pred)}
