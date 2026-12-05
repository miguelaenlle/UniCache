"""Joint policy: session-aware eviction plus cache-aware shortest-work-first admission.

Eviction: generated-token blocks first (never reused), then prompt blocks of
sessions seen only once, then LRU with a bonus for multi-turn sessions.
Admission: order by estimated uncached prompt tokens, with aging so long
prompts are not starved."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

SESSION_BONUS_MS = 8000.0 # idle prompt blocks of multi-turn sessions look this much younger
PROTECT_QUEUED = False       # skip evicting blocks of long sessions with a queued request
PROTECT_TURNS = 19          # (protecting every queued session hurt)
FCFS = False                 # admit in arrival order
DECODE_WEIGHT = 2.0  # queue cost of one expected generated token, in prompt tokens
HITS_TIER = True          # a block with any hit counts as multi-turn
HIT_BONUS_MS = 0.0      # each reuse of a block (up to 4) makes it look this much younger
TURN_BOOST_TOKENS = 800# queue credit per earlier turn of the session
LONG_PROTECT_TURNS = 15      # prompt blocks of sessions this long get LONG_BONUS_MS more
LONG_BONUS_MS = 0.0
DEPTH_MS = 0.0              # each block deeper in its prompt looks this much older
PASS_PREFILL_TOKENS = 0  # admit at most this many uncached prompt tokens per pass (0: no cap)
MIN_RUNNING_TO_CAP = 8       # only cap while at least this many requests run
LONG_TURNS = 1000        # requests of sessions this long go first (their prefix is mostly cached)
URGENT_MS = 30000.0     # requests waiting longer than this go first, oldest first
TTFT_MS = 2000.0             # goodput deadline for the first token
WORK_CAP_TOKENS = 8192 # long prompts all rank as this much work
EARLY_AGING_TOKENS_PER_MS = 0.3 # aging while the deadline can still be met
LATE_MS = 20000.0                # after this long, aging speeds up
LATE_AGING_TOKENS_PER_MS = 0.0  # extra aging per ms past LATE_MS
AGING_TOKENS_PER_MS = 0.3  # each ms waited counts as this many uncached tokens less


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_reqs = defaultdict(set)     # session -> requests seen computing blocks
        self.sess_cached = defaultdict(int)   # session -> cached prompt blocks
        self.bsess = {}                       # block id -> session (prompt blocks)
        self.waiting_sessions = set()         # sessions with a request in the queue
        self.last_idle = {}                   # session -> last time one of its blocks went idle
        self.gaps = []
        self.prev = {}
        self.waits = defaultdict(list)
        self.out_blocks = 0                   # generated-token blocks seen, all requests
        self.out_reqs = set()                 # requests that produced one
        self.sess_out = defaultdict(int)      # session -> generated-token blocks
        self.sess_out_reqs = defaultdict(set)  # session -> requests that produced one

    # ---- cache ----
    def _key(self, b):
        if b.is_output:
            return -1e18
        t = b.idle_since if b.idle_since is not None else 0.0
        if (HITS_TIER and b.hits > 0) or (b.session is not None and len(self.sess_reqs[b.session]) > 1):
            t += SESSION_BONUS_MS
        t += HIT_BONUS_MS * min(b.hits, 4) - DEPTH_MS * b.depth
        if b.session is not None and len(self.sess_reqs[b.session]) >= LONG_PROTECT_TURNS:
            t += LONG_BONUS_MS
        return t

    def on_cached(self, block, now):
        if block.session is not None:
            self.sess_reqs[block.session].add(block.request)
            if not block.is_output:
                self.sess_cached[block.session] += 1
                self.bsess[block.id] = block.session
        if block.is_output:
            self.out_blocks += 1
            self.out_reqs.add(block.request)
            if block.session is not None:
                self.sess_out[block.session] += 1
                self.sess_out_reqs[block.session].add(block.request)

    def on_idle(self, block, now):
        self.seq += 1
        if block.session is not None:
            self.last_idle[block.session] = now
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self._key(block), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.bsess.pop(block.id, None)
        if s is not None:
            self.sess_cached[s] -= 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, bsess, deferred = self.waiting_sessions, self.bsess, []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            if idle.get(bid) != stamp:
                continue
            if bsess.get(bid) in protect:
                deferred.append(entry)   # its session is queued: about to be reused
                continue
            del idle[bid]
            victims.append(bid)
        for entry in deferred:
            if len(victims) < n:
                del idle[entry[2]]
                victims.append(entry[2])
            else:
                heapq.heappush(heap, entry)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        keys = []
        if PROTECT_QUEUED:
            self.waiting_sessions = {w.session for w in waiting if w.session is not None
                                     and len(self.sess_reqs[w.session]) >= PROTECT_TURNS}
        for w in waiting:
            if w.session in self.last_idle and w.request not in self.sess_reqs[w.session]:
                self.gaps.append(w.first_seen - self.last_idle[w.session])
        if FCFS:
            for w in waiting:
                if w.session is not None:
                    self.sess_reqs[w.session].add(w.request)
            return list(range(len(waiting)))
        fresh = {}
        for i, w in enumerate(waiting):
            if w.session is not None:
                self.sess_reqs[w.session].add(w.request)
            cached = 0
            if w.session is not None:
                cached = self.sess_cached.get(w.session, 0) * bs
                cached += TURN_BOOST_TOKENS * min(len(self.sess_reqs[w.session]), 30)
            work = min(max(w.prompt_tokens - w.computed_tokens - cached, 0), WORK_CAP_TOKENS)
            if DECODE_WEIGHT:
                n = len(self.sess_out_reqs.get(w.session, ()))
                if n:
                    out = self.sess_out[w.session] / n
                else:
                    out = self.out_blocks / max(len(self.out_reqs), 1)
                work += DECODE_WEIGHT * out * bs
            waited = now - w.first_seen
            if w.preempted or waited > URGENT_MS or (
                    w.session is not None and len(self.sess_reqs[w.session]) >= LONG_TURNS):
                keys.append((0, w.first_seen, i))   # near the TTFT deadline: oldest first
            else:
                credit = (EARLY_AGING_TOKENS_PER_MS * min(waited, TTFT_MS)
                          + AGING_TOKENS_PER_MS * max(waited - TTFT_MS, 0.0)
                          + LATE_AGING_TOKENS_PER_MS * max(waited - LATE_MS, 0.0))
                keys.append((1, work - credit, i))
            fresh[i] = max(w.prompt_tokens - w.computed_tokens
                           - (self.sess_cached.get(w.session, 0) * bs if w.session is not None else 0), 0)
        keys.sort()
        if PASS_PREFILL_TOKENS and running >= MIN_RUNNING_TO_CAP:
            out, total = [], 0
            for k in keys:
                f = fresh[k[2]]
                if out and total + f > PASS_PREFILL_TOKENS:
                    break
                out.append(k)
                total += f
            keys = out
        cur = {w.request for w in waiting}
        for r, (t, f) in self.prev.items():
            if r not in cur:
                g = 0 if t <= 1 else 1 if t <= 5 else 2 if t <= 20 else 3
                self.waits[g].append(now - f)
        self.prev = {w.request: (len(self.sess_reqs[w.session]) if w.session is not None else 1,
                                 w.first_seen) for w in waiting}
        return [k[2] for k in keys]

    def stats(self):
        g = sorted(self.gaps)
        q = [round(g[int(p * (len(g) - 1))]) for p in (0.1, 0.5, 0.9)] if g else []
        wq = {}
        for k, v in self.waits.items():
            v = sorted(v)
            wq[k] = [len(v)] + [round(v[int(p * (len(v) - 1))]) for p in (0.5, 0.9, 0.99)]
        return {"waits_by_turn": wq, "sessions": len(self.sess_reqs),"turn_gaps": len(g), "gap_p10_p50_p90_ms": q,
                "multi_turn": sum(1 for v in self.sess_reqs.values() if len(v) > 1),
                "out_tokens_per_req": round(self.out_blocks * self.block_size / max(len(self.out_reqs), 1))}
