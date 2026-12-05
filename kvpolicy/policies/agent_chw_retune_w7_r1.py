"""Joint policy: hit-aware eviction (output blocks first, reused prefixes kept
longer) and shortest-estimated-work-first admission with aging."""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 5000.0   # each past hit keeps a block as if it were this much younger
MAX_HITS = 4
SESSION_BONUS_MS = 0.0  # sessions already past turn 1 are likely to return
DEPTH_MS = 0.001         # deeper blocks are worth less: reuse needs the whole prefix
AGE_WEIGHT = 1.0     # tokens of work forgiven per ms waited
MAX_RUNNING = 32        # admit no more than this many at once
URGENT_MS = 60000.0      # waiting longer than this: strict first come first served
CACHED_WEIGHT = 1.0     # extra priority per token the session already has cached
MS_PER_TOKEN = -3.0  # rough prefill cost, to put work and waiting on one scale


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_depth = {}  # session -> {depth: count} of cached prompt blocks
        self.n_hit = 0
        self.n_hit_out = 0
        self.freq = {}  # prefix hash -> hits, survives eviction
        self.hist = {}
        self.seen_req = {}
        self.sess_reqs = {}  # session -> requests seen so far
        self.cached_depth = {}

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        if self.sess_reqs.get(block.session, 0) >= 2:
            now += SESSION_BONUS_MS
        return now + HIT_BONUS_MS * min(block.hits, MAX_HITS) - block.depth * DEPTH_MS

    def on_cached(self, block, now):
        db = "c<64" if block.depth < 64 else "c<256" if block.depth < 256 else "c>=256"
        if block.is_output:
            db = "c_out"
        self.cached_depth[db] = self.cached_depth.get(db, 0) + 1
        if block.session is not None and not block.is_output:
            d = self.sess_depth.setdefault(block.session, [0])
            d[0] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.n_hit += 1
        self.freq[block.hash] = self.freq.get(block.hash, 0) + 1
        if was_idle:
            gap = now - block.idle_since
            b = "gap<1s" if gap < 1e3 else "gap<10s" if gap < 1e4 else "gap<60s" if gap < 6e4 else "gap>=60s"
            self.hist[b] = self.hist.get(b, 0) + 1
        else:
            self.hist["busy"] = self.hist.get("busy", 0) + 1
        db = "d<64" if block.depth < 64 else "d<256" if block.depth < 256 else "d>=256"
        self.hist[db] = self.hist.get(db, 0) + 1
        hb = "h0" if block.hits <= 1 else "h<5" if block.hits < 5 else "h>=5"
        self.hist[hb] = self.hist.get(hb, 0) + 1
        if block.is_output:
            self.n_hit_out += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.session is not None and not block.is_output:
            d = self.sess_depth.get(block.session)
            if d is not None:
                d[0] -= 1
                if d[0] <= 0:
                    del self.sess_depth[block.session]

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
        bs = self.block_size
        sd = self.sess_depth
        scored = []
        for i, w in enumerate(waiting):
            if w.request not in self.seen_req:
                self.seen_req[w.request] = w.preempted
                if w.session is not None:
                    self.sess_reqs[w.session] = self.sess_reqs.get(w.session, 0) + 1
                pb = "p<8k" if w.prompt_tokens < 8192 else "p<16k" if w.prompt_tokens < 16384 else "p<32k" if w.prompt_tokens < 32768 else "p>=32k"
                self.hist[pb] = self.hist.get(pb, 0) + 1
            elif w.preempted and not self.seen_req[w.request]:
                self.seen_req[w.request] = True
                self.hist["preempted"] = self.hist.get("preempted", 0) + 1
            cached = 0
            if w.session is not None:
                d = sd.get(w.session)
                if d is not None:
                    cached = min(d[0] * bs, w.prompt_tokens)
            work = (w.prompt_tokens + CACHED_WEIGHT * cached) * MS_PER_TOKEN
            wait = now - w.first_seen
            if wait > URGENT_MS:
                scored.append((-1e12 - wait, i))  # overdue: oldest first, ahead of all
            else:
                scored.append((work - AGE_WEIGHT * wait, i))
        scored.sort()
        room = max(0, MAX_RUNNING - running)
        return [i for _, i in scored[:room]]

    def stats(self):
        return {"hits": self.n_hit, "hits_output": self.n_hit_out,
                "sessions_cached": len(self.sess_depth), "hist": self.hist,
                "cached": self.cached_depth, "distinct_hashes": len(self.freq)}
