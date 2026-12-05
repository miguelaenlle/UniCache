"""Joint policy: output-first, hit-aware LRU eviction; cheapest-estimated-work-first
admission with aging so old requests are never starved."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 2000.0 # per past hit, an idle block is kept as if this much younger
HIT_CAP = 1
PREEMPTED_FIRST = True  # a preempted request already waited once: admit it before new ones
MULTI_BONUS_MS = 0.0
DEPTH_MS = 0.0
GHOST_BONUS_MS = 0.0  # blocks recomputed after an eviction proved reusable: keep longer
PROTECT_WAITING = False  # keep blocks of queued sessions until nothing else is left (hurt: 13787 ms)  # deeper blocks are less likely shared: treated as idle this much longer per block  # same, for blocks of sessions known to have several turns
AGE_TOKENS_PER_MS = 0.4  # aging: each ms waited cancels this many tokens of estimated work


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> prompt blocks in cache
        self.sess_req = {}  # session -> first request seen computing blocks
        self.multi = set()  # sessions seen with more than one request
        self.reordered = 0
        self.waiting_sessions = set()  # sessions with a request in the queue
        self.deferred = 0
        self.ev_hash = {}  # evicted prompt-block hash -> (bucket, time)
        self.ghost = set()  # ids of cached blocks whose hash had been evicted before
        self.ev_n = defaultdict(int)
        self.ev_back = defaultdict(int)
        self.ev_gap = defaultdict(float)
        self.multi_calls = self.preempted_seen = self.with_cache = self.waiting_seen = 0

    # ---- cache ----
    def on_cached(self, block, now):
        e = self.ev_hash.pop(block.hash, None)
        if e is not None:
            self.ghost.add(block.id)
            self.ev_back[e[0]] += 1
            self.ev_gap[e[0]] += now - e[1]
        s = block.session
        if s is not None:
            if not block.is_output:
                self.sess_blocks[s] += 1
            last = self.sess_req.get(s)
            if last is None:
                self.sess_req[s] = block.request
            elif last != block.request:
                self.multi.add(s)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = (0, 0.0, 0)
        else:
            t = now + HIT_BONUS_MS * min(block.hits, HIT_CAP) - DEPTH_MS * block.depth
            if block.id in self.ghost:
                t += GHOST_BONUS_MS
            if block.session in self.multi:
                t += MULTI_BONUS_MS
            key = (1, t, -block.depth)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.ghost.discard(block.id)
        if not block.is_output:
            b = (min(block.hits, 2), min(block.depth // 128, 3))
            self.ev_hash[block.hash] = (b, now)
            self.ev_n[b] += 1
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, deferred = self.waiting_sessions, []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            if idle.get(bid) == stamp:
                if PROTECT_WAITING and entry[4] in protect:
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
        self.deferred += len(deferred)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs, sb = self.block_size, self.sess_blocks
        keys = []
        self.multi_calls += 1
        for i, w in enumerate(waiting):
            if w.preempted:
                self.preempted_seen += 1
            if w.session in sb:
                self.with_cache += 1
            self.waiting_seen += 1
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0)
            keys.append((not (PREEMPTED_FIRST and w.preempted),
                         work - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        keys.sort()
        out = [k[-1] for k in keys]
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"reordered": self.reordered, "sessions_cached": len(self.sess_blocks),
                "multi_sessions": len(self.multi), "multi_calls": self.multi_calls,
                "preempted_seen": self.preempted_seen, "with_cache": self.with_cache,
                "waiting_seen": self.waiting_seen, "deferred": self.deferred,
                "evict_reuse": {"h%d_d%d" % b: [self.ev_n[b], self.ev_back[b],
                                                round(self.ev_gap[b] / max(self.ev_back[b], 1))]
                                for b in sorted(self.ev_n)}}
