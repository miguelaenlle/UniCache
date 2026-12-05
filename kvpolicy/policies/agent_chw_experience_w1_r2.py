"""Joint policy: cache-aware shortest-job-first admission with aging, and
eviction that spares blocks of sessions with a request waiting.

Eviction order: generated-token blocks first (never reused), then prompt
blocks of sessions nothing in the queue needs (oldest idle first), then
prompt blocks of sessions that have a waiting request.

Admission: estimated work = prompt tokens not covered by the session's
cached prompt blocks; requests are ordered by that work minus a credit for
time spent waiting, so long prompts are delayed but never starved."""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGING = 0.002
DEADLINE = 5.1e5  # ms; past this a request goes ahead of all fresh ones, shortest first
LATE = 6.0e5      # ms; past this, oldest first ahead of everything


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}       # idle output blocks, oldest first
        self.idle = {}           # idle prompt blocks, oldest first
        self.sess_of = {}        # block id -> session (prompt blocks)
        self.cached = defaultdict(int)  # session -> cached prompt blocks
        self.wanted = set()      # sessions with a waiting request
        self.shared = set()      # prompt blocks reused at least once
        self.n_order = 0
        self.n_hit_sess = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_of[block.id] = block.session
            self.cached[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        self.shared.add(block.id)

    def on_evicted(self, block, now):
        self.shared.discard(block.id)
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        s = self.sess_of.pop(block.id, None)
        if s is not None:
            c = self.cached[s] - 1
            if c > 0:
                self.cached[s] = c
            else:
                del self.cached[s]

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        wanted, sess_of, shared = self.wanted, self.sess_of, self.shared
        spared, reused = [], []
        for bid in self.idle:
            if sess_of.get(bid) in wanted:
                spared.append(bid)
                continue
            if bid in shared:
                reused.append(bid)
                continue
            victims.append(bid)
            if len(victims) >= n:
                return victims
        for bid in reused:
            victims.append(bid)
            if len(victims) >= n:
                return victims
        for bid in spared:
            victims.append(bid)
            if len(victims) >= n:
                break
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        cached, bs = self.cached, self.block_size
        wanted = set()
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            hit = 0
            if s is not None:
                wanted.add(s)
                hit = cached.get(s, 0) * bs
            work = max(w.prompt_tokens - hit, 0)
            waited = now - w.first_seen
            if w.preempted:
                work = -1e18
            elif waited > LATE:
                work = -1e17 - 1e16 - waited
            elif waited > DEADLINE:
                work = -1e17 + work
            keys.append((work - AGING * waited, i))
        self.wanted = wanted
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"order_calls": self.n_order, "shared_blocks": len(self.shared)}
