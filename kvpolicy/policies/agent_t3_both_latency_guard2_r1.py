"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by
LRU, with blocks that were ever reused (remembered by hash across evictions)
and blocks of multi-turn sessions kept longer. Blocks of sessions that have a
request waiting in the queue are evicted only as a last resort.

Admission: shortest predicted output first, with a hard age cap. A session's
follow-up is predicted from its previous outputs; requests with no history get
a small constant, so long-talking sessions are pushed back.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.hit_bonus = params.get("hit_bonus", 60000.0)   # ms per past reuse
        self.sess_bonus = params.get("sess_bonus", 60000.0)  # ms for multi-turn sessions
        self.f_cap = params.get("f_cap", 8)
        self.age_ms = params.get("age_ms", 13500.0)        # waited longer: FIFO, first
        self.age_w = params.get("age_w", 0.0005)           # pred blocks per ms waited
        self.base_cost = params.get("base_cost", 6.0)      # pred blocks, no history
        self.sess_nreq = {}     # session -> distinct requests that cached blocks
        self.sess_lastreq = {}  # session -> latest request
        self.sess_ema = {}      # session -> EMA of finished requests' output blocks
        self.req_out = {}       # request -> output blocks cached
        self.hash_val = {}      # evicted prompt hash -> past reuse count
        self.waiting_sess = set()
        self.n_deferred = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        f = block.hits + self.hash_val.get(block.hash, 0)
        if f > 0:
            k += self.hit_bonus * min(f, self.f_cap)
        if self.sess_nreq.get(block.session, 0) >= 2:
            k += self.sess_bonus
        return k

    def on_cached(self, block, now):
        if block.is_output:
            self.req_out[block.request] = self.req_out.get(block.request, 0) + 1
            return
        h = block.hash
        pv = self.hash_val.get(h)
        if pv is not None:  # recomputed after eviction: it is reused
            self.hash_val[h] = pv + 1
        s = block.session
        if s is not None:
            prev = self.sess_lastreq.get(s)
            if prev != block.request:
                if prev is not None:
                    o = self.req_out.pop(prev, 0)
                    e = self.sess_ema.get(s)
                    self.sess_ema[s] = o if e is None else 0.5 * e + 0.5 * o
                    self.req_out[prev] = o
                self.sess_lastreq[s] = block.request
                self.sess_nreq[s] = self.sess_nreq.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = None if block.is_output else block.session
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            hv = self.hash_val
            if len(hv) > 500000:
                hv.clear()
            hv[block.hash] = hv.get(block.hash, 0) + block.hits

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, deferred = self.waiting_sess, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) == e[3]:
                if e[4] in protect:
                    deferred.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        for e in deferred:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        self.n_deferred += len(deferred)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        last, rout, ema = self.sess_lastreq, self.req_out, self.sess_ema
        age_ms, age_w, base = self.age_ms, self.age_w, self.base_cost
        aged, rest = [], []
        for i, w in enumerate(waiting):
            wait = now - w.first_seen
            if w.preempted or wait > age_ms:
                aged.append(i)
            else:
                pred = base
                r = last.get(w.session)
                if r is not None and r != w.request:
                    pred = 0.5 * rout.get(r, 0) + 0.5 * ema.get(w.session, base)
                rest.append((pred - age_w * wait, i))
        rest.sort()
        if len(rout) > 100000:  # keep only sessions' latest requests
            keep = set(last.values())
            self.req_out = {r: o for r, o in rout.items() if r in keep}
        return aged + [i for _, i in rest]

    def stats(self):
        return {"deferred": self.n_deferred, "remembered_hashes": len(self.hash_val)}
