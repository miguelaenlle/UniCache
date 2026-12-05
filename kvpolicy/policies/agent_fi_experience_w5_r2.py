"""Joint policy: output blocks evicted first, then LRU among prompt blocks;
admission by shortest estimated uncached prefill, with aging."""
import heapq
from collections import Counter, defaultdict

from kvpolicy.api import Policy as Base

RATIO_BASE = 1024    # tokens added to the cost before dividing
RATIO_MS = 5000.0 # cost is divided by 1 + wait/RATIO_MS (0 = off)
AGE_TOKENS_PER_MS = 0.05
MRU = False
HOLD_RUN = 12# with this many running, hold back cold big prompts
HOLD_FRAC = 0.7# or when held blocks + this prompt exceed this share of the cache
ONE_RELEASE = True  # release at most one timed-out cold prompt per pass
HOLD_TOK = 4096  # "big": this many uncached prompt tokens
HOLD_MAX_MS = 20000.0  # but never hold a request longer than this  # evict the most recently idle prompt blocks first
MEM_W = 0.0 # each prompt token (blocks it will hold) adds this much cost  # waiting 1 s is worth this many*1000 tokens of priority
HIT_COST = 0.03      # a cached prompt token costs this much of a computed one
TURN_BONUS_MS = 0.0     # extra stay for sessions already past their first turn
DEPTH_MS = 0.0           # each block deeper in the prompt looks this much older
SHORT_BLOCKS = 64        # one-turn sessions that started this short rarely return
SHORT_PENALTY_MS = 0.0# so their blocks go right after output blocks
SIZE_MS = 0.0
DEAD = False  # evict blocks behind a hole first (hurt badly: 26.5 s)         # each cached block of the session buys this much extra stay
OUT_PENALTY = 1e12
GAP_W = -1.0  # each ms of the session's usual reuse gap moves its blocks this much later in line
PROTECT_MS = 0.0  # multi-turn sessions idle less than this go after the rest
DEFER = True       # evict blocks of sessions in the waiting queue last
HIT_BONUS_MS = 0.0   # each past reuse buys a block this much extra stay
NOSESS_PENALTY_MS = 1e9  # sessionless blocks go right after output blocks


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp
        self.seq = 0
        self.sess_blocks = defaultdict(int)   # session -> cached prompt blocks
        self.blk_sess = {}      # id -> session (prompt blocks only)
        self.waiting_sess = set()
        self.sess_last_req = {}
        self.sess_turns = defaultdict(int)  # session -> requests that cached blocks
        self.first_len = {}
        self.hist = [0] * 11
        self.ehist = [0] * 10
        self.gap = {}          # session -> shallowest evicted prompt depth
        self.n_order = 0
        self.n_reorder = 0
        self.preempted = set()
        self.run_hist = [0] * 9
        self.sidle = defaultdict(dict)  # session -> {idle prompt block id: depth}
        self.dead = []          # (id, stamp) of idle blocks behind a hole
        self.n_dead = 0
        self.held = 0           # blocks held by running requests
        self.sgap = {}          # session -> smoothed idle gap before reuse, ms
        self.ggap = 10000.0     # the same over all sessions

    # ---- cache ----
    def on_cached(self, block, now):
        self.held += 1
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1
            self.blk_sess[block.id] = block.session
            lr = self.sess_last_req
            if lr.get(block.session) != block.request:
                lr[block.session] = block.request
                self.sess_turns[block.session] += 1
            if self.sess_turns[block.session] == 1:
                self.first_len[block.session] = block.depth + 1
            if self.gap.get(block.session) == block.depth:
                del self.gap[block.session]  # the new turn refills the hole

    def on_idle(self, block, now):
        self.held -= 1
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = block.session
        if s is not None and not block.is_output:
            self.sidle[s][block.id] = block.depth
            g = self.gap.get(s)
            if g is not None and block.depth > g:
                self.dead.append((block.id, block.stamp))
        if block.is_output:
            k = now - OUT_PENALTY
        else:
            k = (-now if MRU else now) + HIT_BONUS_MS * min(block.hits, 4) - DEPTH_MS * block.depth
            if block.session is not None:
                k += SIZE_MS * self.sess_blocks.get(block.session, 0)
                k += GAP_W * self.sgap.get(block.session, self.ggap)
            if block.session is None:
                k -= NOSESS_PENALTY_MS
            elif self.sess_turns.get(block.session, 0) >= 2:
                k += TURN_BONUS_MS
            elif self.first_len.get(block.session, 0) < SHORT_BLOCKS:
                k -= SHORT_PENALTY_MS
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.held += 1
        self.idle.pop(block.id, None)
        if block.session is not None:
            self.sidle[block.session].pop(block.id, None)
        if was_idle and block.depth == 0:
            d = now - block.idle_since
            s = block.session
            if s is not None:
                g = self.sgap.get(s)
                self.sgap[s] = d if g is None else 0.5 * (g + d)
                self.ggap += 0.05 * (d - self.ggap)
            b = 0
            while b < 9 and d > 1000 * 2 ** b:
                b += 1
            self.hist[b] += 1
            if block.session is None:
                self.hist[-1] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.blk_sess.pop(block.id, None)
        if s is not None:
            if block.depth == 0 and block.idle_since is not None:
                d = now - block.idle_since
                b = 0
                while b < 9 and d > 1000 * 2 ** b:
                    b += 1
                self.ehist[b] += 1
            si = self.sidle.get(s)
            if si is not None:
                si.pop(block.id, None)
            g = self.gap.get(s)
            if g is None or block.depth < g:
                self.gap[s] = block.depth
                if si:
                    d0, idle = block.depth, self.idle
                    for bid, d in si.items():
                        if d > d0 and bid in idle:
                            self.dead.append((bid, idle[bid]))
            c =self.sess_blocks[s] - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        dead = self.dead
        if not DEAD:
            dead.clear()
        while DEAD and dead and len(victims) < n:
            bid, stamp = dead.pop()
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
                self.n_dead += 1
        ws, bsess = self.waiting_sess, self.blk_sess
        deferred, recent = [], []
        turns, cut = self.sess_turns, now - PROTECT_MS
        while heap and len(victims) < n:
            ent = heapq.heappop(heap)
            bid, stamp = ent[2], ent[3]
            if idle.get(bid) == stamp:
                s = bsess.get(bid)
                if DEFER and ws and s in ws:
                    deferred.append(ent)
                    continue
                if ent[0] > cut and s is not None and turns.get(s, 0) >= 2:
                    recent.append(ent)
                    continue
                del idle[bid]
                victims.append(bid)
        # recent multi-turn sessions next, waiting sessions last;
        # put the unused ones back
        for ent in recent + deferred:
            if len(victims) < n:
                del idle[ent[2]]
                victims.append(ent[2])
            else:
                heapq.heappush(heap, ent)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        self.run_hist[min(running // 4, 8)] += 1
        for w in waiting:
            if w.preempted:
                self.preempted.add(w.request)
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        gap = self.gap
        keys = []
        released = False
        for i, w in enumerate(waiting):
            if w.session is not None:
                nb = sb.get(w.session, 0)
                g = gap.get(w.session)
                if g is not None and g < nb:
                    nb = g
                cached = nb * bs
            else:
                cached = 0
            todo = w.prompt_tokens - w.computed_tokens
            hit = min(cached, todo)
            cost = todo - hit + HIT_COST * hit + MEM_W * w.prompt_tokens
            wait = now - w.first_seen
            busy = (running >= HOLD_RUN or self.held + w.prompt_tokens // bs
                    > HOLD_FRAC * self.capacity_blocks)
            if busy and todo - hit > HOLD_TOK and not w.preempted:
                if wait < HOLD_MAX_MS or (ONE_RELEASE and released):
                    continue  # cold big prefill would evict cached sessions
                released = True  # let the oldest timed-out one in, one per pass
            if RATIO_MS:
                cost = (cost + RATIO_BASE) /(1 + wait / RATIO_MS)
            if w.preempted:
                cost -= 1e9
            keys.append((cost - AGE_TOKENS_PER_MS * wait, i))
        keys.sort()
        out = [i for _, i in keys]
        if out != list(range(len(waiting))):
            self.n_reorder += 1
        return out

    def stats(self):
        return {"order_calls": self.n_order, "reordered": self.n_reorder,
                "preempted_reqs": len(self.preempted),
                "running_hist_x4": self.run_hist,
                "sessions_cached": len(self.sess_blocks),
                "head_hit_idle_hist_1s_x2": self.hist,
                "head_evict_idle_hist_1s_x2": self.ehist,
                "turns_hist": sorted(Counter(min(t, 20) for t in self.sess_turns.values()).items()),
                "turn1_blocks_bucket_returned": sorted(Counter(
                    (min(L // 32, 16), self.sess_turns[s] > 1)
                    for s, L in self.first_len.items()).items())}
