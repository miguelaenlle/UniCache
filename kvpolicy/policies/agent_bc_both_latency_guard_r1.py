"""Joint policy: session-aware eviction plus cache-aware, aged shortest-first admission.

Eviction: generated-token blocks go first (never reused). Prompt blocks are
evicted in order of idle_since + bonus, where the bonus reflects how likely the
block is to be reused soon: shared-prefix blocks (already hit) and blocks of
sessions that have come back quickly before get extra time; first-turn
sessions (about a third ever return) get none. Blocks of sessions with a
request waiting in the queue are kept as long as possible.

Admission: requests that have waited longer than AGE_MS go first in arrival
order (protects the tail); the rest are shortest-job-first on estimated work:
prefill tokens not cached for the session plus the session's past output
length (learned from its output blocks)."""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 45000.0
OUT_W = 10.0           # prefill-token equivalents per predicted output token
SCORE_MODE = 1         # 1: KV footprint x duration; 0: work + OUT_W * output
PREFILL_W = 0.25      # passes-equivalent per uncached prompt token
HOT_HITS = 3
B_HOT_MS = 1800000.0     # bonus for blocks reused at least HOT_HITS times
B_SHARED_MS = 150000.0  # bonus for blocks that have been reused
B_FAST_MS = 150000.0# bonus for sessions past turn 1 whose last gap was short
B_SLOW_MS = 0.0       # bonus for sessions past turn 1 whose last gap was long
B_FIRST_MS = 0.0       # bonus for first-turn sessions
GAP_FAST_MS = 60000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}     # idle output blocks, oldest first
        self.heap = []         # (key, seq, id, stamp, session) for idle prompt blocks
        self.idle = {}         # idle prompt block id -> stamp of its live heap entry
        self.seq = 0
        self.sess_blocks = {}  # session -> number of cached prompt blocks
        self.blk_sess = {}     # block id -> session (cached prompt blocks)
        self.waiting_sess = set()
        self.req_out = {}      # running request -> [session, first, last output depth]
        self.sess_out = {}     # session -> smoothed output length, blocks
        self.out_n = 0
        self.out_sum = 0
        self.sess_end = {}     # session -> when its last request finished
        self.sess_turns = {}   # session -> requests seen
        self.sess_gap = {}     # session -> last gap between its turns, ms
        self.seen = set()
        self.req_prompt = {}   # request -> prompt tokens, until it finishes
        self.bk_n = [0] * 40   # output length by prompt-length bucket (bit length)
        self.bk_sum = [0] * 40
        self.protected_evicted = 0
        self.pre_seen = set()
        self.n_preempt = 0
        self.run_hist = [0] * 33

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            if r not in self.req_out:
                self.req_out[r] = [block.session, block.depth, block.depth]
            else:
                self.req_out[r][2] = block.depth
            return
        s = block.session
        self.blk_sess[block.id] = s
        self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            rec = self.req_out.pop(block.request, None)
            if rec is not None:
                s, lo, hi = rec
                blocks = hi - lo + 1
                self.out_n += 1
                self.out_sum += blocks
                p = self.req_prompt.pop(block.request, None)
                if p is not None:
                    k = p.bit_length()
                    self.bk_n[k] += 1
                    self.bk_sum[k] += blocks
                if s is not None:
                    self.sess_end[s] = now
                    prev = self.sess_out.get(s)
                    self.sess_out[s] = blocks if prev is None else 0.5 * (prev + blocks)
            return
        s = block.session
        if block.hits >= HOT_HITS:
            bonus = B_HOT_MS
        elif block.hits:
            bonus = B_SHARED_MS
        elif self.sess_turns.get(s, 1) >= 2:
            bonus = B_FAST_MS if self.sess_gap.get(s, 0) < GAP_FAST_MS else B_SLOW_MS
        else:
            bonus = B_FIRST_MS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (now + bonus, self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        s = self.blk_sess.pop(block.id, 0)
        if s != 0:
            c = self.sess_blocks.get(s, 0) - 1
            if c <= 0:
                self.sess_blocks.pop(s, None)
            else:
                self.sess_blocks[s] = c

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        if len(victims) >= n:
            return victims
        heap, idle, ws = self.heap, self.idle, self.waiting_sess
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if e[4] is not None and e[4] in ws:
                held.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        for e in held:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
                self.protected_evicted += 1
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        seen = self.seen
        for w in waiting:
            if w.preempted and (w.request, w.first_seen) not in self.pre_seen:
                self.pre_seen.add((w.request, w.first_seen))
                self.n_preempt += 1
            if w.request not in seen:
                seen.add(w.request)
                self.req_prompt[w.request] = w.prompt_tokens
                s = w.session
                self.sess_turns[s] = self.sess_turns.get(s, 0) + 1
                e = self.sess_end.get(s)
                if e is not None:
                    self.sess_gap[s] = now - e
        if waiting:
            self.run_hist[min(running, 32)] += 1
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        old, rest = [], []
        sb, so, bs = self.sess_blocks, self.sess_out, self.block_size
        mean_out = self.out_sum / self.out_n if self.out_n else 0.0
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen >= AGE_MS:
                old.append(i)
            else:
                s = w.session
                cached = sb.get(s, 0) * bs if s is not None else 0
                work = w.prompt_tokens - min(cached, w.prompt_tokens)
                out = so.get(s, mean_out) if s is not None else mean_out
                if SCORE_MODE == 1:
                    o = bs * out
                    rest.append(((w.prompt_tokens + o) * (o + PREFILL_W * work), i))
                else:
                    rest.append((work + OUT_W * bs * out, i))
        rest.sort()
        return old + [i for _, i in rest]

    def stats(self):
        return {
            "protected_evicted": self.protected_evicted,
            "finished": self.out_n,
            "mean_out_blocks": self.out_sum / self.out_n if self.out_n else 0,
            "heap_size": len(self.heap),
            "preemptions": self.n_preempt,
            "running_when_queue": self.run_hist,
            "out_by_prompt_bits": {k: round(self.bk_sum[k] / self.bk_n[k], 1)
                                   for k in range(40) if self.bk_n[k]},
            "n_by_prompt_bits": {k: self.bk_n[k] for k in range(40) if self.bk_n[k]},
        }
