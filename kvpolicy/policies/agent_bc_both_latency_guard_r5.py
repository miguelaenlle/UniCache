"""Joint policy.

Eviction: generated-token blocks first (never reused). Prompt blocks leave in
order of idle time plus a bonus for sessions likely to come back (later turns
return more often); blocks of a session that has a request waiting are kept
until nothing else is left.

Admission: the cache is the bottleneck, so admit the request with the smallest
predicted (run time x blocks held) first, minus the time it has waited. The
run time comes from the mean output length seen so far for requests of the
same turn and prompt-length class. Requests waiting over URGENT_MS and
preempted ones go first. Room is kept for running requests to grow.
"""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

ITL_MS = 36.0
PREFILL_MS_PER_TOKEN = 1.5
SESSION_WEIGHT = 0.5  # weight of the session's previous output length in the prediction
AGING = 1.0         # ms of predicted work forgiven per ms waited
URGENT_MS = 30000.0# waited this long: admit in arrival order, ahead of all
RESERVE_PER_RUN = 20  # free blocks kept per running request for its output
RETURN_BONUS_MS = 60000.0
PROTECT_WAITING = True
HIT_BONUS_MS = 20000.0  # times log2(1 + past reuses)  # idle-time credit per unit of return probability
P_RETURN = (0.3, 0.32, 0.5, 0.53, 0.59, 0.62, 0.65)  # by session turn


def len_class(p):
    return 0 if p < 512 else 1 if p < 2048 else 2 if p < 4096 else 3 if p < 8192 else 4


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # generated-token blocks, oldest idle first
        self.idle = {}       # prompt block id -> (stamp, session)
        self.heap = []
        self.seq = 0
        self.cached_n = 0
        self.out_blocks = defaultdict(int)   # request -> output blocks so far
        self.req_class = {}                  # request -> (turn, len class)
        self.done = set()
        self.sess_turns = defaultdict(int)
        self.sess_cached = defaultdict(int)  # session -> cached prompt blocks
        self.waiting_sessions = set()
        self.sess_out = {}                   # session -> output tokens of its last finished turn
        self.cls = defaultdict(lambda: [600.0 * 5, 5])  # mean output tokens, with a prior
        self.foot_sum = 5000.0
        self.foot_n = 1
        self.deferred = 0

    # ---- cache ----
    def on_cached(self, block, now):
        self.cached_n += 1
        if block.is_output:
            self.out_blocks[block.request] += 1
        elif block.session is not None:
            self.sess_cached[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            # output blocks are never shared: one turning idle means its request ended
            r = block.request
            if r not in self.done and r in self.req_class:
                self.done.add(r)
                c = self.cls[self.req_class[r]]
                o = self.out_blocks.pop(r, 0) * self.block_size
                c[0] += o
                c[1] += 1
                if block.session is not None:
                    self.sess_out[block.session] = o
            return
        s = block.session
        p = P_RETURN[min(self.sess_turns.get(s, 1), 6)] if s is not None else 0.3
        self.seq += 1
        self.idle[block.id] = (block.stamp, s)
        key = now + RETURN_BONUS_MS * p
        if block.hits:
            key += HIT_BONUS_MS * math.log2(1 + block.hits)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.cached_n -= 1
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            self.sess_cached[block.session] -= 1

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, idle, ws = self.heap, self.idle, self.waiting_sessions
        kept = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            info = idle.get(e[2])
            if info is None or info[0] != e[3]:
                continue
            if info[1] in ws:
                kept.append(e)
                continue
            del idle[e[2]]
            victims.append(e[2])
        for e in kept:
            if len(victims) < n:
                self.deferred += 1
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        keys = []
        urgent = []
        ws = set()
        for i, w in enumerate(waiting):
            ws.add(w.session)
            k = self.req_class.get(w.request)
            if k is None:
                t = 1
                if w.session is not None:
                    self.sess_turns[w.session] += 1
                    t = self.sess_turns[w.session]
                k = (min(t, 6), len_class(w.prompt_tokens))
                self.req_class[w.request] = k
            waited = now - w.first_seen
            if waited >= URGENT_MS or w.preempted:
                urgent.append(i)
                continue
            s, c = self.cls[k]
            cached = self.sess_cached.get(w.session, 0) * self.block_size if w.session is not None else 0
            uncached = max(w.prompt_tokens - cached, 0)
            out = s / c
            so = self.sess_out.get(w.session)
            if so is not None:
                out += SESSION_WEIGHT * (so - out)
            pred = out * ITL_MS + uncached * PREFILL_MS_PER_TOKEN
            # the cache is the bottleneck: weight by the blocks held while running
            foot = w.prompt_tokens + 0.5 * out
            self.foot_sum += foot
            self.foot_n += 1
            pred *= foot * self.foot_n / self.foot_sum
            keys.append((pred - AGING * waited, i))
        ws.discard(None)
        if PROTECT_WAITING:
            self.waiting_sessions = ws
        keys.sort()
        ranked = urgent + [i for _, i in keys]
        if RESERVE_PER_RUN <= 0:
            return ranked
        # hold back what would leave running requests no room to grow (avoids preemption)
        bs = self.block_size
        avail = self.capacity_blocks - (self.cached_n - len(self.idle) - len(self.idle_out)) - running
        avail -= RESERVE_PER_RUN * running
        res = []
        for i in ranked:
            need = waiting[i].prompt_tokens // bs + 1
            if need > avail and res:
                break
            avail -= need + RESERVE_PER_RUN
            res.append(i)
        return res

    def stats(self):
        return {"deferred_evictions": self.deferred, "heap": len(self.heap)}
