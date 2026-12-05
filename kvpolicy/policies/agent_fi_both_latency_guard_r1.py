"""Joint policy: value-aware eviction plus cache-aware, aged shortest-work-first admission.

Eviction: generated-token blocks first (never reused). Prompt blocks are ranked
when they turn idle by idle time plus a bonus for blocks that have been reused
(shared prefixes, multi-turn sessions) and for sessions with several turns, and
the smallest key goes first. Blocks of sessions with a request in the queue go
last.

Admission: estimate each waiting request's uncached prompt work from how many
prompt blocks its session still has cached, and admit the least work first.
Waiting time lowers the key so nothing starves; past AGE_MS a request goes
ahead of everything in arrival order.
"""
import heapq
import math

from kvpolicy.api import Policy as Base

AGE_MS = 25000.0   # beyond this wait, strict arrival order
WAIT_WEIGHT = 0.5 # tokens of work forgiven per ms waited
TURN_BONUS_MS = 0.0  # session seen with two or more requests
FOOTPRINT = 0.1      # work charged per prompt token, cached or not


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}     # idle output blocks, oldest first
        self.heap = []         # (key, seq, id, stamp, session) of idle prompt blocks
        self.live = {}         # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = {}  # session -> number of cached prompt blocks
        self.sess_req = {}     # session -> last request seen computing a block
        self.sess_turns = {}   # session -> distinct requests seen
        self.waiting_sess = set()
        self.sess_rank = {}    # session -> position of its first request in the last order
        self.n_protect_used = 0
        self.ev_hits = [0, 0, 0, 0]
        self.hit_age = []
        self.hit_turn1 = []
        self.ev_age = []
        self.ev_turn1 = 0
        self.preempt_seen = set()
        self.last_pre = None
        self.n_pre_passes = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None:
            return
        self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1
        if self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        key = now
        if self.sess_turns.get(block.session, 0) >= 2:
            key += TURN_BONUS_MS
        self.seq += 1
        self.live[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.session, block.depth))

    def on_hit(self, block, now, was_idle):
        if was_idle and block.idle_since is not None:
            self.hit_age.append(now - block.idle_since)
            self.hit_turn1.append(self.sess_turns.get(block.session, 0) <= 1)
        self.idle_out.pop(block.id, None)
        self.live.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.live.pop(block.id, None)
        s = block.session
        if block.is_output or s is None:
            return
        self.ev_hits[min(block.hits, 3)] += 1
        if block.idle_since is not None:
            self.ev_age.append(now - block.idle_since)
        self.ev_turn1 += self.sess_turns.get(s, 0) <= 1
        c = self.sess_blocks.get(s, 0) - 1
        if c > 0:
            self.sess_blocks[s] = c
        else:
            self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, live, protected = self.heap, self.live, self.waiting_sess
        deferred = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            if live.get(e[2]) != e[3]:
                continue
            if e[4] in protected:
                deferred.append(e)
                continue
            del live[e[2]]
            victims.append(e[2])
        if len(victims) < n and deferred:
            # Queued sessions must give up blocks: take them from the session
            # admitted last, deepest blocks first, so its prefix stays usable.
            rank = self.sess_rank
            deferred.sort(key=lambda e: (-rank.get(e[4], 0), -e[5]))
        for e in deferred:
            if len(victims) < n:
                del live[e[2]]
                victims.append(e[2])
                self.n_protect_used += 1
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sb = self.sess_blocks
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        for w in waiting:
            if w.preempted:
                self.preempt_seen.add(w.request)
                if w.request != self.last_pre:
                    self.n_pre_passes += 1
        old, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if age >= AGE_MS or w.preempted:
                old.append((w.first_seen, i))
                continue
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0) + FOOTPRINT * w.prompt_tokens
            rest.append((work - WAIT_WEIGHT * age, i))
        old.sort()
        rest.sort()
        out = [i for _, i in old] + [i for _, i in rest]
        rank = {}
        for r, i in enumerate(out):
            s = waiting[i].session
            if s is not None and s not in rank:
                rank[s] = r
        self.sess_rank = rank
        return out

    def stats(self):
        h = {}
        for t in self.sess_turns.values():
            k = min(t, 12)
            h[k] = h.get(k, 0) + 1
        def qs(v):
            v = sorted(v)
            return [round(v[int(p * (len(v) - 1))]) for p in (0.1, 0.5, 0.9, 0.99)] if v else None
        return {"preempted_requests": len(self.preempt_seen), "preempt_waiting_passes": self.n_pre_passes,
                "hit_idle_age_ms": qs(self.hit_age), "n_idle_hits": len(self.hit_age),
                "idle_hits_turn1_sess": sum(self.hit_turn1),
                "evict_idle_age_ms": qs(self.ev_age), "evicted_turn1_sess": self.ev_turn1,
                "protected_evictions": self.n_protect_used,
                "turn_hist": sorted(h.items()),
                "evicted_prompt_hits_0_1_2_3+": self.ev_hits}
