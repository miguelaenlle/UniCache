"""Joint policy: frequency-aware eviction + cache-aware, aged shortest-work-first admission.

Eviction, in order: generated-token blocks (never reused); prompt blocks never
reused ("cold"), least recently idle first; prompt blocks that have been reused
("hot", mostly prefixes shared across sessions), lowest
idle_time / HOT_TAU_MS + ln(1 + hits) first, so frequently reused prefixes
outlive recent one-off reuse but age out once they stop being used. Blocks of
sessions with a request in the queue are skipped while anything else can go.

Admission: rank waiting requests by the prompt tokens they would still have to
compute (prompt minus what their session holds in cache), minus an ageing
credit; anything waiting longer than a hard limit goes first, oldest first.
"""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE_WEIGHT = 0.5         # tokens of credit per ms waited
    HARD_WAIT_MS = 15000.0   # past this, strict first come first served
    HOT_TAU_MS = 300000.0 # hot key: one unit of ln(1+hits) is worth this much recency
    HOT_HEAP = True          # False: hot blocks in plain LRU order
    FCFS = False
    RESERVE_SKIP_MS = 15000.0  # requests waiting this long ignore the reserve
    FAST_GAP_MS = 120000.0   # a session whose last gap was shorter than this...
    FAST_KEEP_MS = 90000.0  # ...keeps its prompt blocks this long after its request ends
    RESERVE_FAST = False     # admission also leaves fast sessions' idle blocks alone
    RESERVE = 400      # blocks kept free at admission (0: no admission control)
    PENDING_MS = 2000.0      # an admitted prompt counts as pending this long

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}    # idle output blocks, oldest first
        self.cold = {}        # idle never-reused prompt block id -> session, oldest first
        self.hot = {}         # idle reused prompt block id -> stamp
        self.hot_heap = []    # (key, seq, id, stamp)
        self.seq = 0
        self.depths = defaultdict(set)  # session -> depths of cached prompt blocks
        self.blk = {}         # block id -> (session, depth) for cached prompt blocks
        self.waiting_sessions = set()
        self.n = defaultdict(int)
        self.pre_seen = set()
        self.seen = set()
        self.last_end = {}   # session -> last time one of its blocks turned idle
        self.prev_gap = {}   # session -> gap before its latest turn, ms
        self.fast_until = {} # session -> time until which its idle blocks are kept
        self.pending = {}       # request -> (blocks, expiry ms) for just-admitted prompts
        self.last_waiting = {}  # request -> estimated blocks, from the previous pass
        self.live_blocks = 0
        self.cold_count = defaultdict(int)  # session -> its idle cold blocks

    # ---- cache ----
    def on_cached(self, block, now):
        self.live_blocks += 1
        if not block.is_output and block.session is not None:
            self.blk[block.id] = (block.session, block.depth)
            self.depths[block.session].add(block.depth)

    def on_idle(self, block, now):
        s = block.session
        if s is not None:
            self.last_end[s] = now
            if self.prev_gap.get(s, self.FAST_GAP_MS) < self.FAST_GAP_MS:
                self.fast_until[s] = now + self.FAST_KEEP_MS
        if block.is_output:
            self.out_idle[block.id] = None
        elif block.hits:
            self.seq += 1
            self.hot[block.id] = block.stamp
            key = now / self.HOT_TAU_MS + math.log1p(block.hits) if self.HOT_HEAP else self.seq
            heapq.heappush(self.hot_heap, (key, self.seq, block.id, block.stamp))
        else:
            self.cold[block.id] = s
            if s is not None:
                self.cold_count[s] += 1

    def drop_cold(self, bid):
        if bid in self.cold:
            s = self.cold.pop(bid)
            if s is not None:
                c = self.cold_count[s] - 1
                if c:
                    self.cold_count[s] = c
                else:
                    del self.cold_count[s]

    def on_hit(self, block, now, was_idle):
        self.drop_cold(block.id)
        self.hot.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.live_blocks -= 1
        self.drop_cold(block.id)
        self.hot.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        e = self.blk.pop(block.id, None)
        if e is not None:
            d = self.depths.get(e[0])
            if d is not None:
                d.discard(e[1])
                if not d:
                    del self.depths[e[0]]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        protect = self.waiting_sessions
        fast = self.fast_until
        skipped, kept = [], []
        for bid, sess in self.cold.items():
            if len(victims) >= n:
                return victims
            if sess is None:
                victims.append(bid)
            elif sess in protect:
                skipped.append(bid)
            elif fast.get(sess, 0.0) > now:
                kept.append(bid)
            else:
                victims.append(bid)
        for bid in kept:
            if len(victims) >= n:
                return victims
            victims.append(bid)
            self.n["fast_evicted"] += 1
        heap, hot = self.hot_heap, self.hot
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if hot.get(bid) == stamp:
                del hot[bid]
                victims.append(bid)
                self.n["hot_evicted"] += 1
        for bid in skipped:
            if len(victims) >= n:
                break
            victims.append(bid)
            self.n["protect_broken"] += 1
        return victims


    def cached_tokens(self, session):
        d = self.depths.get(session)
        return len(d) * self.block_size if d else 0

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        n = self.n
        for w in waiting:
            s = w.session
            if s is None or w.request in self.seen:
                continue
            self.seen.add(w.request)
            t = self.last_end.get(s)
            if t is None:
                continue
            g = now - t
            pg = self.prev_gap.get(s)
            gb = "g<15" if g < 15000 else "g<60" if g < 60000 else "g>=60"
            if pg is None:
                n["gap1_" + gb] += 1
            else:
                pb = "p<15" if pg < 15000 else "p<60" if pg < 60000 else "p>=60"
                n[pb + "_" + gb] += 1
            self.prev_gap[s] = g
        if waiting:
            n["q_calls"] += 1
            n["q_running_full" if running >= 32 else "q_running_lt32"] += 1
            if waiting[0].preempted:
                n["q_preempted_head"] += 1
                r = waiting[0].request
                if r not in self.pre_seen:
                    self.pre_seen.add(r)
                    n["preempted_reqs"] += 1
                    n["preempted_tok"] += waiting[0].prompt_tokens
            idle = len(self.cold) + len(self.hot) + len(self.out_idle)
            held = self.live_blocks - idle
            n["held_sum"] += held
            n["live_sum"] += self.live_blocks
            n["held_max"] = max(n["held_max"], held)
            if running < 32:
                n["q_lt32_len"] += len(waiting)
        if not waiting:
            self.last_waiting = {}
            return []
        late, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if age >= self.HARD_WAIT_MS:
                late.append((w.first_seen, i))
                continue
            work = w.prompt_tokens
            if w.session is not None:
                work = max(0, work - self.cached_tokens(w.session))
            rest.append((work - self.AGE_WEIGHT * age, i))
        late.sort()
        rest.sort()
        out = [i for _, i in late] + [i for _, i in rest]
        if self.RESERVE <= 0:
            return out
        # admission control: keep a reserve of blocks for running requests' growth
        # and for the idle cache; prompts just admitted count until computed
        pend = self.pending
        cur = {w.request for w in waiting}
        for r, b in self.last_waiting.items():
            if r not in cur:
                pend[r] = (b, now + self.PENDING_MS)
        for r in [r for r, v in pend.items() if v[1] <= now]:
            del pend[r]
        self.last_waiting = {}
        idle = len(self.cold) + len(self.hot) + len(self.out_idle)
        free = self.capacity_blocks - (self.live_blocks - idle) - sum(v[0] for v in pend.values())
        if self.RESERVE_FAST:
            fu, ws = self.fast_until, self.waiting_sessions
            free -= sum(c for s, c in self.cold_count.items()
                        if fu.get(s, 0.0) > now and s not in ws)
        budget = free - self.RESERVE
        kept = []
        skip_before = now - self.RESERVE_SKIP_MS
        for i in out:
            w = waiting[i]
            need = self.need_blocks(w)
            self.last_waiting[w.request] = need
            if w.first_seen <= skip_before:
                kept.append(i)  # overdue: the engine alone decides if it fits
                budget -= need
            elif need <= budget or (not kept and running == 0):
                kept.append(i)
                budget -= need
            else:
                self.n["held_back"] += 1
                break
        for w in waiting:
            if w.request not in self.last_waiting:
                self.last_waiting[w.request] = self.need_blocks(w)
        return kept

    def need_blocks(self, w):
        work = w.prompt_tokens
        if w.session is not None:
            work = max(0, work - self.cached_tokens(w.session))
        return work // self.block_size + 1

    def stats(self):
        return dict(self.n)
