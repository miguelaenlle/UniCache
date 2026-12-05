"""Joint policy: think-time-aware LRU eviction, first come first served admission.

Eviction is least recently used, except that a block's idle time is moved back
by a fraction of its session's typical think time (median of the session's
recent gaps between a request ending and the next arriving), capped. Sessions
that come back slowly lose their blocks earlier; quick sessions keep them
longer. Blocks of a session that has a request waiting in the queue are
skipped while anything else can be evicted, since that request is about to
reuse them.
"""
import heapq

from kvpolicy.api import Policy as Base


def q(xs):
    if not xs:
        return []
    s = sorted(xs)
    return [round(s[int(f * (len(s) - 1))]) for f in (0, .1, .25, .5, .75, .9, .99, 1)]


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.c = params.get("c", 0.25)
        self.gap_cap = params.get("gap_cap", 60000.0)
        self.default_gap = params.get("default_gap", 12000.0)
        self.out_first = params.get("out_first", True)
        self.protect = params.get("protect", True)
        self.heap = []
        self.idle = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.last_end = {}   # session -> time its latest request ended
        self.gaps = {}       # session -> recent think times
        self.pred_gap = {}   # session -> median of recent think times
        self.waiting = set() # sessions with a request in the queue
        self.seen = set()
        self.n_deferred = 0
        self.sched = params.get("sched", False)
        self.run_cap = params.get("run_cap", 12)
        self.max_wait = params.get("max_wait", 1000.0)
        self.sess = {}       # session -> {depth: block id} cached prompt blocks
        self.default_svc = params.get("default_svc", 700.0)
        self.prev = {}
        self.admit = {}      # running request -> (admitted at, session)
        self.svc = {}        # session -> service time of its last request
        self.last_now = 0.0

    # ---- cache ----
    def on_idle(self, block, now):
        a = self.admit.pop(block.request, None)
        if a is not None:
            self.svc[a[1]] = now - a[0]
        s = block.session
        key = now
        if s is not None:
            self.last_end[s] = now
            key = now - self.c * min(self.pred_gap.get(s, self.default_gap), self.gap_cap)
        tier = 0 if (block.is_output and self.out_first) else 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (tier, key, self.seq, block.id, block.stamp, s))

    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess.setdefault(block.session, {})[block.depth] = block.id

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        d = self.sess.get(block.session)
        if d is not None and d.get(block.depth) == block.id:
            del d[block.depth]
            if not d:
                del self.sess[block.session]

    def cached_tokens(self, w):
        d = self.sess.get(w.session)
        if not d:
            return 0
        nmax = w.prompt_tokens // self.block_size
        k = 0
        while k < nmax and k in d:
            k += 1
        return k * self.block_size

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        waiting = self.waiting if self.protect else ()
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[3]
            if idle.get(bid) != e[4]:
                continue
            if e[5] in waiting:
                deferred.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n:
            # nothing else left: take protected blocks too, in key order
            deferred.sort()
            k = n - len(victims)
            for e in deferred[:k]:
                del idle[e[3]]
                victims.append(e[3])
            deferred = deferred[k:]
        self.n_deferred += len(deferred)
        for e in deferred:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        ws = set()
        for w in waiting:
            s = w.session
            ws.add(s)
            if w.request not in self.seen:
                self.seen.add(w.request)
                t = self.last_end.get(s)
                if t is not None:
                    h = self.gaps.setdefault(s, [])
                    h.append(now - t)
                    if len(h) > 16:
                        del h[0]
                    srt = sorted(h)
                    self.pred_gap[s] = srt[len(srt) // 2]
        # requests that left the queue since the last pass were admitted
        cur = {w.request: w.session for w in waiting}
        for r, s in self.prev.items():
            if r not in cur and r not in self.admit:
                self.admit[r] = (self.last_now, s)
        self.prev = cur
        self.last_now = now
        self.waiting = ws
        if running >= self.run_cap:
            return []
        if not self.sched or len(waiting) <= 1:
            return list(range(len(waiting)))
        old, keys = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > self.max_wait:
                old.append(i)
            else:
                keys.append((w.prompt_tokens - self.cached_tokens(w), i))
        keys.sort()
        return old + [i for _, i in keys]

    def stats(self):
        return {"deferred": self.n_deferred}
