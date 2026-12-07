"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks never
hit from sessions seen only once, then least recently used prompt blocks.
Admission: first come, first served (submissions 7, 17 and 18 showed it beats
shortest-uncached-prefill and shortest-predicted-output orderings)."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        # idle blocks, oldest idle first
        self.idle_out = {}   # idle output blocks
        self.idle_cold = {}  # request -> its idle cold blocks (never hit, session seen once)
        self.cold_of = {}    # cold block id -> request
        self.idle = {}       # other idle prompt blocks
        self.sess_last = {}  # session -> last request seen computing prompt blocks
        self.sess_reqs = {}  # session -> number of requests seen
        # queue diagnostics (behaviour does not read them)
        self.q_first = {}    # session -> first request shown in order()
        self.q_maxwait = {}  # class -> longest head wait (ms)
        self.q_slack = 0
        self.q_free = [0, 0, 0, 0]  # free slots 1, 2-4, 5-8, 9+
        self.q_over = 0      # slack calls where first (free) waiters' prompts > 8192
        self.q_front = ()    # first (free) waiters at the last slack call
        self.q_front_n = 0
        self.q_carry = 0     # of those, still waiting at the next call

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None:
            return
        if self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif block.hits == 0 and self.sess_reqs.get(block.session, 1) <= 1:
            r = block.request
            self.cold_of[block.id] = r
            grp = self.idle_cold.get(r)
            if grp is None:
                grp = self.idle_cold[r] = {}
            grp[block.id] = None
        else:
            self.idle[block.id] = None

    def _drop(self, bid):
        self.idle.pop(bid, None)
        self.idle_out.pop(bid, None)
        r = self.cold_of.pop(bid, None)
        if r is not None:
            grp = self.idle_cold[r]
            del grp[bid]
            if not grp:
                del self.idle_cold[r]

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        if len(victims) < n:
            # cold tier: most recently ended prompt first, its tail first
            for r in reversed(self.idle_cold):
                victims.extend(islice(self.idle_cold[r], n - len(victims)))
                if len(victims) >= n:
                    break
        if len(victims) < n:
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if waiting:
            self._diag(waiting, running, now)
        return list(range(len(waiting)))

    def _diag(self, waiting, running, now):
        if self.q_front:
            ids = {w.request for w in waiting}
            self.q_carry += sum(1 for r in self.q_front if r in ids)
            self.q_front = ()
        for w in waiting:
            if w.session is not None and w.session not in self.q_first:
                self.q_first[w.session] = w.request
        h = waiting[0]
        turn = "t1" if self.q_first.get(h.session) == h.request else "tn"
        p = h.prompt_tokens
        pc = "p<512" if p < 512 else "p512-2k" if p < 2048 else "p2k-4k" if p < 4096 else "p4k+"
        for k in (turn, pc):
            wt = now - h.first_seen
            if wt > self.q_maxwait.get(k, 0):
                self.q_maxwait[k] = wt
        free = 32 - running
        if free > 0:
            self.q_slack += 1
            self.q_free[0 if free == 1 else 1 if free <= 4 else 2 if free <= 8 else 3] += 1
            front = waiting[:free]
            if sum(w.prompt_tokens for w in front) > 8192:
                self.q_over += 1
            self.q_front = tuple(w.request for w in front)
            self.q_front_n += len(front)

    def stats(self):
        out = {
            "sessions": len(self.sess_reqs),
            "multi_sessions": sum(1 for c in self.sess_reqs.values() if c > 1),
            "slack_calls": self.q_slack,
            "slack_free_1/2-4/5-8/9+": self.q_free,
            "slack_front_prompt_over_8192": self.q_over,
            "slack_front_n": self.q_front_n,
            "slack_front_still_waiting_next": self.q_carry,
        }
        for k, v in self.q_maxwait.items():
            out["maxwait_" + k] = round(v)
        return out
