"""Joint policy: frequency-protected LRU eviction (output blocks first),
shortest-prompt-first admission with aging so no request waits too long."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 60000.0   # each past hit keeps a block as if it went idle this much later
MAX_HITS = 8
HOT_MS = 1200000.0       # any reused block outranks every session bonus
SESSION_BONUS_MS = 300000.0 # blocks of sessions that already came back once
AGE_MS = 20000.0         # waiting this long outranks any prompt-length advantage
FCFS = False
TOKENS_PER_MS = 0.02 # exchange rate between prompt tokens and waiting time


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.n = {"cached": 0, "out": 0, "hit": 0, "hit_idle": 0, "hit_shallow": 0,
                  "evict_hit0": 0, "evict_hitpos": 0, "sess_none": 0}
        self.sess_req = {}      # session -> (last request, its first cached time)
        self.gaps = []
        self.evicted_sess = {}  # session -> evicted prompt blocks since its last request
        self.lost = 0
        self.sess_n = {}        # session -> requests seen
        self.ev_hash = {}
        self.rc = []
        self.fh_age, self.fh_depth, self.ev_age, self.ev_depth = [], [], [], []

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        if block.hits:
            k += HOT_MS + HIT_BONUS_MS * min(block.hits, MAX_HITS)
        if self.sess_n.get(block.session, 0) >= 2:
            k += SESSION_BONUS_MS
        return k

    def on_cached(self, block, now):
        self.n["cached"] += 1
        e = self.ev_hash.pop(block.hash, None)
        if e is not None:
            ev_t, age, hits, sess, nreq = e
            self.rc.append((now - ev_t, age, hits, block.depth,
                            1 if sess == block.session else 0, nreq))
        if block.is_output:
            self.n["out"] += 1
        if block.session is None:
            self.n["sess_none"] += 1
        sr = self.sess_req.get(block.session)
        if sr is None or sr[0] != block.request:
            if sr is not None:
                self.gaps.append(now - sr[1])
                self.lost += self.evicted_sess.pop(block.session, 0)
                self.n["returns"] = self.n.get("returns", 0) + 1
            self.sess_req[block.session] = (block.request, now)
            self.sess_n[block.session] = self.sess_n.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n["hit"] += 1
        if was_idle:
            self.n["hit_idle"] += 1
        if block.depth < 64:
            self.n["hit_shallow"] += 1
        if block.hits == 1 and block.session is not None:
            self.fh_age.append(now - block.cached_at)
            self.fh_depth.append(block.depth)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if block.hits == 0 and len(self.ev_age) < 200000:
            self.ev_age.append(now - block.cached_at)
            self.ev_depth.append(block.depth)
        self.n["evict_hit0" if block.hits == 0 else "evict_hitpos"] += 1
        if not block.is_output:
            self.ev_hash[block.hash] = (now, now - block.cached_at, block.hits, block.session,
                                        self.sess_n.get(block.session, 0))
            self.evicted_sess[block.session] = self.evicted_sess.get(block.session, 0) + 1
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if FCFS:
            return list(range(len(waiting)))

        def score(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            age = now - w.first_seen
            if age >= AGE_MS:
                return -1e12 - age
            return w.prompt_tokens / TOKENS_PER_MS - age
        return sorted(range(len(waiting)), key=score)

    def stats(self):
        d = dict(self.n)
        g = sorted(self.gaps)
        if g:
            d["gap_q"] = [round(g[int(q * (len(g) - 1))]) for q in (0.1, 0.25, 0.5, 0.75, 0.9)]
        d["lost_blocks_returning"] = self.lost
        qs = (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)
        for name, g in (("fh_age", self.fh_age), ("fh_depth", self.fh_depth),
                        ("ev_age", self.ev_age), ("ev_depth", self.ev_depth)):
            g = sorted(g)
            if g:
                d[name] = [len(g)] + [round(g[int(q * (len(g) - 1))]) for q in qs]
        rc = self.rc
        d["rc_n"] = len(rc)
        if rc:
            for j, name in enumerate(("rc_gap", "rc_age", "rc_hits", "rc_depth")):
                g = sorted(r[j] for r in rc)
                d[name] = [round(g[int(q * (len(g) - 1))]) for q in qs]
            d["rc_same_sess"] = sum(r[4] for r in rc)
            d["rc_hits0"] = sum(1 for r in rc if r[2] == 0)
            d["rc_sessreq_ge2"] = sum(1 for r in rc if r[5] >= 2)
            gb = [0] * 8  # recompute gap buckets: <10s,<30,<60,<120,<300,<600,<1200,more
            for r in rc:
                t = r[0]
                gb[sum(1 for c in (10e3, 30e3, 60e3, 120e3, 300e3, 600e3, 1200e3) if t >= c)] += 1
            d["rc_gap_hist"] = gb
        b = [0] * 8
        for x in self.fh_depth:
            b[min(x // 64, 7)] += 1
        d["fh_depth_hist64"] = b
        b = [0] * 8
        for x in self.ev_depth:
            b[min(x // 64, 7)] += 1
        d["ev_depth_hist64"] = b
        return d
