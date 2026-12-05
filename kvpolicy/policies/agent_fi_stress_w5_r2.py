"""Joint policy: output-first, session-aware LRU eviction; cheapest-prefill-first
admission with aging so long prompts are not starved."""
import heapq

from kvpolicy.api import Policy as Base

SESSION_BONUS_MS = 0.0  # blocks of multi-turn sessions are kept as if this much younger
HIT_BONUS_MS = 0.0       # per past hit (shared prefixes)
AGING_TOK_PER_MS = 0.5
OUT_W = 20.0                 # prompt-token equivalent of one expected output token
PROTECT_MAX = 4000          # cap on protected blocks skipped per eviction call   # waiting 1 ms offsets this many uncached prompt tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp
        self.seq = 0
        self.sess_blocks = {}    # session -> cached prompt blocks
        self.sess_of = {}        # block id -> session
        self.n_sched = 0
        self.waiting_sessions = set()
        self.last_req = {}
        self.turns = {}
        self.sess_out = {}       # session -> output blocks generated so far
        self.out_blocks = 0
        self.n_turns = 0
        self.ns_cached = self.ns_hits = self.xturn_hits = self.other_hits = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        if self.turns.get(block.session, 0) >= 2:
            k += SESSION_BONUS_MS
        k += HIT_BONUS_MS * min(block.hits, 4)
        return k - block.depth * 1e-3

    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks += 1
            s = block.session
            self.sess_out[s] = self.sess_out.get(s, 0) + 1
        if block.session is None:
            self.ns_cached += 1
        elif self.last_req.get(block.session) != block.request:
            self.last_req[block.session] = block.request
            self.turns[block.session] = self.turns.get(block.session, 0) + 1
            self.n_turns += 1
        if not block.is_output and block.session is not None:
            self.sess_of[block.id] = block.session
            self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if block.session is None:
            self.ns_hits += 1
        elif block.request != self.last_req.get(block.session, block.request):
            self.xturn_hits += 1
        else:
            self.other_hits += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.sess_of.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks.get(s, 1) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect, sess_of, deferred = self.waiting_sessions, self.sess_of, []
        while heap and len(victims) < n:
            item = heapq.heappop(heap)
            bid, stamp = item[2], item[3]
            if idle.get(bid) == stamp:
                if protect and sess_of.get(bid) in protect and len(deferred) < PROTECT_MAX:
                    deferred.append(item)
                    continue
                del idle[bid]
                victims.append(bid)
        k = max(n - len(victims), 0)  # heap ran dry: fall back to protected blocks, oldest first
        for item in deferred[:k]:
            del idle[item[2]]
            victims.append(item[2])
        for item in deferred[k:]:
            heapq.heappush(heap, item)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_sched += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1 or AGING_TOK_PER_MS is None:
            return list(range(len(waiting)))
        bs, sb, so, turns = self.block_size, self.sess_blocks, self.sess_out, self.turns
        nreq = self.n_turns
        g_out = self.out_blocks * bs / nreq if nreq else 0.0
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = sb.get(s, 0) * bs if s is not None else 0
            cost = max(w.prompt_tokens - cached, 0) - w.computed_tokens
            t = turns.get(s, 0)
            out = so.get(s, 0) * bs / t if t else g_out
            cost += OUT_W * out
            keys.append((cost - AGING_TOK_PER_MS * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"sessions_cached": len(self.sess_blocks), "ns_cached": self.ns_cached,
                "ns_hits": self.ns_hits, "xturn_hits": self.xturn_hits,
                "other_hits": self.other_hits, "sessions": len(self.last_req)}
