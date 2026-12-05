"""Joint policy: cache-aware eviction plus cost-aware admission with aging.

Eviction: generated-token blocks first (never reused). Idle prompt blocks are
ranked by when they turned idle, but blocks nobody is likely to reuse (a
session's only request so far, never hit) count as `cold_ms` older. Blocks
of sessions with a request waiting are skipped while anything else remains.
Admission: shortest estimated uncached prompt first, with aging so that
long-waiting requests are not starved.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # idle generated-token blocks, oldest first
        self.heap = []       # (key, seq, id, stamp, session) for idle prompt blocks
        self.idle = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.sess_last = {}  # session -> last request seen
        self.sess_turns = defaultdict(int)
        self.sess_out = defaultdict(int)  # session -> generated-token blocks
        self.tot_out = 0
        self.waiting_sess = set()
        self.itl_ms = float(params.get("itl_ms", 22.0))
        self.pf_ms = float(params.get("pf_ms", -1.0))
        self.out_w = float(params.get("out_w", 0.0))
        self.cold_ms = float(params.get("cold_ms", 1e9))
        self.turn_ms = float(params.get("turn_ms", 5000.0))
        self.turn_cap = int(params.get("turn_cap", 20))
        self.aging =float(params.get("aging", 2.0))   # tokens per ms waited
        self.guard_ms = float(params.get("guard_ms", 10000.0))
        self.n_skipped = 0
        self.n_cold = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_turns[s] += 1
        if not block.is_output:
            self.sess_blocks[s] += 1
        else:
            self.sess_out[s] += 1
            self.tot_out += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        key = block.idle_since if block.idle_since is not None else now
        turns = self.sess_turns[block.session] if block.session is not None else 0
        if block.hits == 0 and turns < 2:
            key -= self.cold_ms
            self.n_cold += 1
        else:
            key += self.turn_ms * min(turns, self.turn_cap)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = self.sess_blocks
            s[block.session] -= 1
            if s[block.session] <= 0:
                del s[block.session]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, idle, ws = self.heap, self.idle, self.waiting_sess
        skipped = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if e[4] is not None and e[4] in ws:
                skipped.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n:
            self.n_skipped += 1
            k = n - len(victims)
            for e in skipped[:k]:
                del idle[e[2]]
                victims.append(e[2])
            skipped = skipped[k:]
        for e in skipped:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        sb = self.sess_blocks
        bs = self.block_size
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        aging, guard = self.aging, self.guard_ms
        glob_out = self.tot_out * bs / max(1, len(self.sess_turns))
        keys = []
        for i, w in enumerate(waiting):
            wait = now - w.first_seen
            if w.preempted or wait > guard:
                keys.append((0, w.first_seen, i))
                continue
            s = w.session
            turns = self.sess_turns.get(s, 0) if s is not None else 0
            if turns:
                out = self.sess_out[s] * bs / turns
            else:
                out = glob_out
            cached = sb.get(s, 0) * bs if s is not None else 0
            cost = (w.prompt_tokens - min(cached, w.prompt_tokens) + 64) * self.pf_ms + out * self.itl_ms * self.out_w
            keys.append((1, cost - aging * wait, i))
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        return {
            "fallback_skips": self.n_skipped,
            "cold_idle_events": self.n_cold,
            "sessions": len(self.sess_turns),
        }
