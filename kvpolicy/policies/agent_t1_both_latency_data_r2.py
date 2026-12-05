"""Joint policy: session-aware eviction plus cache-aware admission order.

Eviction: generated-token blocks go first (never reused). Prompt blocks are kept
in a heap keyed by the time they turned idle plus a bonus that grows with how
likely their session is to send another request (a session with one request
returns 33% of the time, one with two or more about 90%+).

Admission: preempted requests first; then requests ordered by an estimate of
the prompt tokens they still have to compute (prompt minus what the session has
cached), with aging so long prompts are not starved.
"""
import heapq

from kvpolicy.api import Policy as Base

BONUS_ONE_REQ_MS = -10000.0
DEAD_FIRST = False          # evict blocks of a prompt the session moved past     # session has sent one request so far
BONUS_MULTI_MS = 15000.0
MANY_K = 6                  # from this many requests on...
BONUS_MANY_MS = 45000.0    # ...the session almost surely returns # session has sent two or more, no gap measured yet
GAP_LONG_MS = 60000.0       # smoothed gap above this: no bonus (it returns after eviction anyway)
GAP_EMA = 0.3
AGE_TOKENS_PER_MS = 0.0     # aging for the shortest-first order
OUT_WEIGHT = 64.0          # prompt tokens one predicted generated token is worth
STARVE_MS = 4000.0         # waited this long: goes ahead, in arrival order
MAX_DEFER = 4000            # cap on protected blocks skipped per eviction call


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of the live heap entry
        self.out = {}            # idle output blocks, insertion-ordered
        self.seq = 0
        self.sess_reqs = {}      # session -> number of distinct requests seen
        self.sess_last_req = {}  # session -> last request id seen
        self.sess_blocks = {}    # session -> live prompt blocks it computed
        self.n_order = 0
        self.sess_idle = {}      # session -> {idle prompt block id: depth}
        self.n_dead = 0
        self.preempted_seen = {}
        self.n_evict_calls = 0
        self.n_out_evicted = 0
        self.sess_idle_at = {}   # session -> when its prompt blocks last turned idle
        self.sess_gap = {}       # session -> smoothed idle gap before its next request
        self.waiting_sessions = set()  # sessions with a request in the queue
        self.out_blocks = {}     # request -> generated blocks (measurement)
        self.req_info = {}       # request -> (session, prompt_tokens)
        self.sess_cur = {}       # session -> latest request seen in the queue
        self.sess_prev = {}      # session -> the one before it

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output:
            self.out_blocks[block.request] = self.out_blocks.get(block.request, 0) + 1
            return
        if s is None:
            return
        if self.sess_last_req.get(s) != block.request:
            self.sess_last_req[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
            # the new prompt diverged here: the session's idle blocks at or past
            # this depth belong to an older prompt and will not be reused
            si = self.sess_idle.get(s)
            if si and DEAD_FIRST:
                d = block.depth
                dead = [bid for bid, dep in si.items() if dep >= d]
                for bid in dead:
                    del si[bid]
                    if self.idle.pop(bid, None) is not None:
                        self.out[bid] = None
                        self.n_dead += 1
            t = self.sess_idle_at.get(s)
            if t is not None:
                g = now - t
                old = self.sess_gap.get(s)
                self.sess_gap[s] = g if old is None else GAP_EMA * g + (1 - GAP_EMA) * old
        self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        s = block.session
        k = self.sess_reqs.get(s, 1) if s is not None else 1
        if k <= 1:
            bonus = BONUS_ONE_REQ_MS
        else:
            g = self.sess_gap.get(s)
            bonus = (BONUS_MULTI_MS if k < MANY_K else BONUS_MANY_MS) if g is None or g < GAP_LONG_MS else 0.0
        if s is not None:
            self.sess_idle_at[s] = now
            si = self.sess_idle.get(s)
            if si is None:
                si = self.sess_idle[s] = {}
            si[block.id] = block.depth
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (now + bonus, self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)
        si = self.sess_idle.get(block.session)
        if si:
            si.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)
        s = block.session
        si = self.sess_idle.get(s)
        if si is not None:
            si.pop(block.id, None)
            if not si:
                del self.sess_idle[s]
        if s is not None and not block.is_output:
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        victims = []
        out = self.out
        self.n_evict_calls += 1
        while out and len(victims) < n:
            bid = next(iter(out))
            del out[bid]
            victims.append(bid)
        self.n_out_evicted += len(victims)
        heap, idle, ws = self.heap, self.idle, self.waiting_sessions
        deferred = []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            if idle.get(bid) != stamp:
                continue
            if entry[4] in ws and len(deferred) < MAX_DEFER:
                deferred.append(entry)
                continue
            del idle[bid]
            victims.append(bid)
        for entry in deferred:
            if len(victims) < n:  # nothing else left: evict them after all
                if idle.get(entry[2]) == entry[3]:
                    del idle[entry[2]]
                    victims.append(entry[2])
            else:
                heapq.heappush(heap, entry)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        bs = self.block_size
        sb = self.sess_blocks
        keys = []
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        seen, cur, prev, ob = self.req_info, self.sess_cur, self.sess_prev, self.out_blocks
        for i, w in enumerate(waiting):
            s = w.session
            if w.request not in seen:
                seen[w.request] = (s, w.prompt_tokens)
                if s is not None:
                    if s in cur:
                        prev[s] = cur[s]
                    cur[s] = w.request
            waited = now - w.first_seen
            if w.preempted:
                if w.request not in self.preempted_seen:
                    self.preempted_seen[w.request] = w.prompt_tokens
                keys.append((0, 0.0, i))
                continue
            if waited >= STARVE_MS:
                keys.append((1, w.first_seen, i))
                continue
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            todo = w.prompt_tokens - max(cached, w.computed_tokens)
            if todo < 0:
                todo = 0
            p = prev.get(s) if s is not None else None
            if p is not None:
                out = ob.get(p, 0)
            else:
                pt = w.prompt_tokens
                out = 5.3 if pt < 512 else 2.4 if pt < 2048 else 0.3
            keys.append((2, todo + OUT_WEIGHT * bs * out - AGE_TOKENS_PER_MS * waited, i))
        return sorted(range(len(waiting)), key=lambda i: keys[i])

    def stats(self):
        return {"sessions": len(self.sess_reqs), "order_calls": self.n_order,
                "dead_blocks_demoted": self.n_dead,
                "preempted_requests": len(self.preempted_seen),
                "preempted_prompt_tokens": sum(self.preempted_seen.values()),
                "evict_calls": self.n_evict_calls, "out_evicted": self.n_out_evicted}
