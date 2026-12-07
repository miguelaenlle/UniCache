"""Eviction: generated-token blocks first, then idle prompt blocks ranked by
when they turned idle plus a bonus per past hit (shared prefixes live longer).
Admission: shortest prompt first, aged by arrival time."""
import heapq
from collections import Counter
from itertools import islice

from kvpolicy.api import Policy as Base

OUTPUT_FIRST = False
HIT_BONUS_MS = 20000.0  # each past hit is worth this much extra idle-time credit
MAX_HITS = 8
MS_PER_TOKEN = 1.0  # aging: each prompt token counts as this many ms of later arrival
BASE_WORST_MS = 19200.0  # submission 0's worst TTFT


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        # measurement
        self.lru = {}  # insertion-ordered idle set: what LRU would evict
        self.n_victims = 0
        self.n_not_lru = 0
        self.n_cached = 0
        self.n_output = 0
        self.hit_hist = Counter()
        self.hit_depth = Counter()
        self.idle_age_on_hit = []
        self.prompt_hist = Counter()
        self.sess_last = {}
        self.pending = {}  # request -> (first_seen, bucket, later_turn)
        self.active = set()  # requests waiting at the last pass
        self.prev_now = 0.0
        self.waits = {}  # bucket -> list of queue waits
        self.waits_turn2 = []

    # ---- cache ----
    def on_cached(self, block, now):
        self.n_cached += 1
        if block.is_output:
            self.n_output += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        self.lru[block.id] = None
        if block.is_output and OUTPUT_FIRST:
            key = -2e18 + now
        else:
            key = now + HIT_BONUS_MS * min(block.hits, MAX_HITS)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.lru.pop(block.id, None)
        self.hit_depth[min(block.depth // 64, 8)] += 1
        if was_idle and block.idle_since is not None and len(self.idle_age_on_hit) < 200000:
            self.idle_age_on_hit.append(now - block.idle_since)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.lru.pop(block.id, None)
        self.hit_hist[min(block.hits, 10)] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        lru_pick = set(islice(self.lru, len(victims)))
        self.n_victims += len(victims)
        self.n_not_lru += sum(1 for v in victims if v not in lru_pick)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        present = set()
        for w in waiting:
            present.add(w.request)
            if w.request not in self.pending:
                b = min(w.prompt_tokens // 2048, 15)
                self.prompt_hist[b] += 1
                later = False
                if w.session is not None:
                    later = w.session in self.sess_last
                    self.sess_last[w.session] = w.first_seen
                self.pending[w.request] = (w.first_seen, b, later)
        # requests gone since the last pass were admitted in it
        gone = [r for r in self.active if r not in present]
        self.active = present
        for r in gone:
            fs, b, later = self.pending[r]
            wait = self.prev_now - fs
            self.waits.setdefault(b, []).append(wait)
            if later:
                self.waits_turn2.append(wait)
        self.prev_now = now
        # shortest prompt first with aging; preempted requests first
        return sorted(range(len(waiting)), key=lambda i: (
            not waiting[i].preempted,
            waiting[i].first_seen + MS_PER_TOKEN * (waiting[i].prompt_tokens - waiting[i].computed_tokens)))

    def stats(self):
        def pct(xs):
            xs = sorted(xs)
            if not xs:
                return None
            return [round(xs[int(p * (len(xs) - 1))]) for p in (0.5, 0.99)] + [round(xs[-1]), len(xs)]
        allw = [x for v in self.waits.values() for x in v]
        return {
            "cached": self.n_cached,
            "output_blocks": self.n_output,
            "victims": self.n_victims,
            "victims_not_lru": self.n_not_lru,
            "evicted_hits_hist": dict(self.hit_hist),
            "hit_depth_x64": dict(self.hit_depth),
            "idle_age_on_hit_ms_p50_99": pct(self.idle_age_on_hit)[:2] if self.idle_age_on_hit else None,
            "prompt_hist_x2k": dict(self.prompt_hist),
            "wait_p50_p99_max_n_by_x2k": {b: pct(v) for b, v in sorted(self.waits.items())},
            "wait_turn2plus": pct(self.waits_turn2),
            "wait_all": pct(allw),
            "waits_over_base_worst": sum(1 for x in allw if x > BASE_WORST_MS),
        }
