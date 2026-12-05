"""Joint policy: session-aware eviction plus cache-aware shortest-job-first admission.

Eviction: generated-token blocks go first (never reused). Prompt blocks are
ranked by when they turned idle (LRU), shifted earlier for sessions whose
think time (end of a turn to arrival of the next) is long, deepest first
within a request. Blocks of sessions that have a request waiting are skipped
while anything else is evictable.

Admission: requests are ordered by estimated uncached prompt tokens, minus an
aging credit for time spent waiting, so cheap cache hits go first without
starving long misses.
"""
import heapq
import math

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 2.0# aging credit: tokens of cost forgiven per ms waited
GAP_WEIGHT = 0.0         # idle-time shift per ms of predicted think time
GAP_ALPHA = 0.5          # EWMA weight of the latest think time
DEFAULT_GAP = 15000.0
FREQ_BOOST_MS = 0.0      # idle-time credit per doubling of hit rate above FREQ_BASE
FREQ_BASE = 4.0          # hits per minute that one session alone produces
EARLY_TURNS = 5          # sessions this young often end and think longer
EARLY_PENALTY_MS = 15000.0
PASS_NEW_TOKENS = 2560 # admit at most this many estimated uncached tokens per pass
PROTECT_WAITING = True  # keep blocks of sessions with a request in the queue
PER_FREE_SLOT = 0       # extra per-pass budget for each free running slot


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.info = {}           # id -> session
        self.sess_blocks = {}    # session -> present prompt blocks
        self.waiting_sessions = set()
        self.seq = 0
        self.end = {}            # session -> time its last block turned idle
        self.gap = {}            # session -> EWMA think time, ms
        self.seen_req = set()
        self.cut = {}            # session -> shallowest evicted depth of its own prompt blocks
        self.prev_plen = {}      # session -> prompt length of its previous request
        # stats
        self.deferred = 0
        self.n_gap = 0
        self.err_sess = 0.0
        self.err_glob = 0.0
        self.age_sum = 0.0
        self.n_evict = 0
        self.preempted = 0
        self.held = 0
        self.turns = {}
        self.plen = {}
        self.by_turn = [[0, 0.0] for _ in range(9)]
        self.by_plen = [[0, 0.0] for _ in range(9)]

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.info[block.id] = block.session
            self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1
            c = self.cut.get(block.session)
            if c is not None and block.depth <= c:
                del self.cut[block.session]  # recomputing from the hole onward

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = block.session
        if s is not None:
            self.end[s] = now
        if block.is_output:
            key = 0.0 - 1e15
        else:
            rate = block.hits * 60000.0 / (now - block.cached_at + 1000.0)  # hits per minute
            boost = FREQ_BOOST_MS * math.log2(rate / FREQ_BASE) if rate > FREQ_BASE else 0.0
            if self.turns.get(s, 0) < EARLY_TURNS:
                boost -= EARLY_PENALTY_MS
            key = now + boost - block.depth * 1e-3
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, s, now))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.info.pop(block.id, None)
        if s is not None:
            if block.depth < self.cut.get(s, 1 << 30):
                self.cut[s] = block.depth
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protected = self.waiting_sessions if PROTECT_WAITING else ()
        skipped = []
        while heap and len(victims) < n:
            item = heapq.heappop(heap)
            bid, stamp = item[2], item[3]
            if idle.get(bid) != stamp:
                continue
            if item[4] is not None and item[4] in protected:
                skipped.append(item)
                continue
            del idle[bid]
            victims.append(bid)
            self.age_sum += now - item[5]
            self.n_evict += 1
        i = 0
        while len(victims) < n and i < len(skipped):
            item = skipped[i]
            i += 1
            del idle[item[2]]
            victims.append(item[2])
        self.deferred += len(skipped) - i
        for item in skipped[i:]:
            heapq.heappush(heap, item)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        seen = self.seen_req
        for w in waiting:
            if w.request in seen:
                continue
            seen.add(w.request)
            if w.preempted:
                self.preempted += 1
            s = w.session
            self.turns[s] = self.turns.get(s, 0) + 1
            self.prev_plen[s] = self.plen.get(s, 0)
            self.plen[s] = w.prompt_tokens
        bs = self.block_size
        sb = self.sess_blocks
        scored = []
        for i, w in enumerate(waiting):
            s = w.session
            # own prompt blocks still cached; crude, but it beat a prefix-exact estimate
            cached = sb.get(s, 0) * bs if s is not None else 0
            cost = max(w.prompt_tokens - cached, 0)
            age = now - w.first_seen
            scored.append((cost - AGE_TOKENS_PER_MS * age, i, cost))
        scored.sort()
        out, budget = [], PASS_NEW_TOKENS + PER_FREE_SLOT * max(32 - running, 0)
        for _, i, cost in scored:
            if out and cost > budget:
                break
            out.append(i)
            budget -= cost
        self.held += len(scored) - len(out)
        return out

    def stats(self):
        return {"deferred": self.deferred, "held": self.held,
                "mean_idle_age_at_evict_ms": round(self.age_sum / max(self.n_evict, 1))}
