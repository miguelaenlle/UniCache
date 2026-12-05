"""Joint policy: value-weighted LRU eviction, first come first served admission.

Idle blocks are kept in a heap keyed by an "effective idle time": the time the
block turned idle plus a bonus for evidence that it will be reused (it has been
hit before, or its session has already sent more than one request). Generated
token blocks are never reused, so they go first."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0     # bonus for a block that was reused at least once
HIT_EXTRA_MS = 15000.0     # extra per further hit, capped
HIT_CAP = 8
MULTI_BONUS_MS = 40000.0   # bonus for blocks of sessions with >1 request
HOLD_AFTER_ADMIT_MS = 0.0  # holding back arrivals did not help (submission 4)
MAX_HOLD_MS = 300.0
AGE_MS = 1000.0
DEPTH_MS = 20.0            # deeper blocks age faster: shallow prefixes are shared more


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.seq = 0
        self.sess_reqs = {}      # session -> set of request ids (capped)
        self.n_hits = 0
        self.n_idle = 0
        self.gap = [0, 0, 0, 0]
        self.hit_depth = [0, 0, 0]
        self.hit_same = [0, 0]
        self.qlen = [0, 0, 0, 0]
        self.prev_waiting = set()
        self.last_admit = -1e18
        self.n_held = 0

    def _key(self, block, now):
        if block.is_output:
            return -1e18
        k = now - DEPTH_MS * block.depth
        h = block.hits
        if h > 0:
            k += HIT_BONUS_MS + HIT_EXTRA_MS * min(h - 1, HIT_CAP)
        s = block.session
        if s is not None:
            reqs = self.sess_reqs.get(s)
            if reqs is not None and len(reqs) > 1:
                k += MULTI_BONUS_MS
        return k

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            reqs = self.sess_reqs.get(s)
            if reqs is None:
                self.sess_reqs[s] = {block.request}
            elif len(reqs) < 3:
                reqs.add(block.request)

    def on_idle(self, block, now):
        self.seq += 1
        self.n_idle += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self._key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hits += 1
        if was_idle and block.idle_since is not None:
            g = now - block.idle_since
            b = 0 if g < 1000 else 1 if g < 10000 else 2 if g < 60000 else 3
            self.gap[b] += 1
        self.hit_depth[0 if block.depth < 64 else 1 if block.depth < 256 else 2] += 1
        same = block.session is not None and block.session in self.sess_reqs \
            and len(self.sess_reqs[block.session]) > 1
        self.hit_same[1 if block.hits else 0] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        if len(heap) > 4 * self.capacity_blocks:
            live = [e for e in heap if idle.get(e[2]) == e[3]]
            heapq.heapify(live)
            self.heap = live
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.qlen[min(len(waiting), 3)] += 1
        # Hold new arrivals briefly after an admission, so that a request sharing
        # a prefix with the one just admitted can hit its blocks once computed.
        cur = {w.request for w in waiting}
        if any(r not in cur for r in self.prev_waiting):
            self.last_admit = now
        self.prev_waiting = cur
        if now - self.last_admit < HOLD_AFTER_ADMIT_MS:
            out = [i for i, w in enumerate(waiting)
                   if w.preempted or now - w.first_seen >= MAX_HOLD_MS]
            if len(out) < len(waiting):
                self.n_held += 1
            return out
        if len(waiting) < 2:
            return [0]
        # Preempted and long-waiting requests keep their place; the rest go
        # shortest prompt first.
        return sorted(range(len(waiting)), key=lambda i: (
            0 if waiting[i].preempted or now - waiting[i].first_seen > AGE_MS else 1,
            waiting[i].prompt_tokens - waiting[i].computed_tokens, i))

    def stats(self):
        return {"hits": self.n_hits, "idle_events": self.n_idle,
                "sessions": len(self.sess_reqs), "gap_lt1s_10s_60s_more": self.gap,
                "hit_depth_lt64_256_more": self.hit_depth,
                "hit_first_vs_repeat": self.hit_same, "qlen0_1_2_3p": self.qlen, "held": self.n_held}
