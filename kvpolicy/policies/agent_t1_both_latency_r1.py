"""Joint policy: session-aware eviction plus shortest-job-first admission.

Eviction: generated-token blocks first (never reused). Prompt blocks are ranked
by the time they turned idle plus a bonus for sessions that have already had
two or more turns (most sessions have one turn; long sessions keep coming back).
Blocks of sessions with a request waiting are skipped while anything else is
evictable. Admission: order waiting requests by estimated uncached prompt
tokens plus a weighted guess of output length (the session's last output),
aged by time waited so long jobs are not starved."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []       # (key, seq, id, stamp) for idle prompt blocks
        self.idle = {}       # id -> stamp of the live heap entry
        self.out_idle = {}   # generated-token blocks
        self.seq = 0
        self.sess = {}       # block id -> session
        self.depths = defaultdict(lambda: defaultdict(int))  # session -> depth -> cached blocks
        self.waiting_sessions = set()
        self.turns = defaultdict(int)
        self.seen_req = set()
        self.out_req = {}    # session -> (request, output blocks it cached)
        self.out_sum = 0.0   # running output-block totals for the global mean
        self.out_n = 0
        self.age_ms = params.get("age_ms", 1.0)      # tokens of credit per ms waited
        self.bonus_ms = params.get("bonus_ms", 120000.0)
        self.bonus1_ms = params.get("bonus1_ms", 0.0)  # head start for first turns  # head start for multi-turn sessions
        self.w_out = params.get("w_out", 0.0)
        self.at_depth = {}   # (session, depth) -> latest prompt block there
        self.dead = {}       # idle prompt blocks superseded by a newer prompt
        self.n_dead = 0
        self.last_arr = {}   # session -> last arrival
        self.gap = {}        # session -> smoothed gap between its arrivals
        self.gap_w = params.get("gap_w", 1.0)
        self.last_end = {}   # session -> last time one of its blocks turned idle
        self.think = params.get("think", True)  # gap from last end, not last arrival       # prompt tokens per predicted output token
        self.protect_fallbacks = 0
        self.preempted = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if block.is_output:
            r, c = self.out_req.get(s, (None, 0))
            if r == block.request:
                self.out_req[s] = (r, c + 1)
            else:
                if r is not None:
                    self.out_sum += c
                    self.out_n += 1
                self.out_req[s] = (block.request, 1)
            return
        self.sess[block.id] = s
        self.depths[s][block.depth] += 1
        # an older idle block of this session at the same depth is a prompt
        # the session has moved away from: it will not be reused
        key = (s, block.depth)
        old = self.at_depth.get(key)
        self.at_depth[key] = block.id
        if old is not None and old in self.idle:
            self.dead[old] = None
            self.n_dead += 1

    def on_idle(self, block, now):
        if block.session is not None:
            self.last_end[block.session] = now
        if block.is_output:
            self.out_idle[block.id] = None
            return
        key = now
        g = self.gap.get(block.session)
        if g is not None:
            key += self.bonus_ms - min(self.gap_w * g, self.bonus_ms)
        else:
            key += self.bonus1_ms
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        self.dead.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        self.dead.pop(block.id, None)
        s = self.sess.pop(block.id, None)
        if s is not None:
            key = (s, block.depth)
            if self.at_depth.get(key) == block.id:
                del self.at_depth[key]
            d = self.depths[s]
            d[block.depth] -= 1
            if d[block.depth] <= 0:
                del d[block.depth]
                if not d:
                    del self.depths[s]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        idle = self.idle
        for bid in self.dead:
            if len(victims) >= n:
                return victims
            if bid in idle:
                del idle[bid]
                victims.append(bid)
        heap, idle, sess, ws = self.heap, self.idle, self.sess, self.waiting_sessions
        held = []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            if idle.get(bid) != stamp:
                continue
            if ws and sess.get(bid) in ws:
                held.append(entry)
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n and held:
            self.protect_fallbacks += 1
            held.sort()
            while held and len(victims) < n:
                entry = held.pop(0)
                del idle[entry[2]]
                victims.append(entry[2])
        for entry in held:
            heapq.heappush(heap, entry)
        return victims

    def cached_tokens(self, session):
        d = self.depths.get(session)
        if not d:
            return 0
        k = 0
        while k in d:
            k += 1
        return k * self.block_size

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.request not in self.seen_req:
                self.seen_req.add(w.request)
                s = w.session
                self.turns[s] += 1
                last = self.last_end.get(s) if self.think else self.last_arr.get(s)
                if last is not None:
                    gap = max(w.first_seen - last, 0.0)
                    g = self.gap.get(s)
                    self.gap[s] = gap if g is None else 0.5 * g + 0.5 * gap
                self.last_arr[s] = w.first_seen
                if w.preempted:
                    self.preempted += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        mean_out = (self.out_sum / self.out_n if self.out_n else 8.0) * self.block_size
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = self.cached_tokens(s) if s is not None else 0
            work = max(w.prompt_tokens - min(cached, w.prompt_tokens), 0)
            o = self.out_req.get(s)
            out = o[1] * self.block_size if o is not None else mean_out
            keys.append((work + self.w_out * out - self.age_ms * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"protect_fallbacks": self.protect_fallbacks, "seen": len(self.seen_req),
                "preempted_seen": self.preempted, "dead": self.n_dead,
                "mean_out_tokens": round(self.out_sum / max(self.out_n, 1) * self.block_size)}
