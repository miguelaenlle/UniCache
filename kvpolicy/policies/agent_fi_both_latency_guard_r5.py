"""Joint policy: LRU eviction that spares sessions with a queued request, and
cache-aware shortest-prefill-first admission with aging.
"""
from kvpolicy.api import Policy as Base

AGING = 0.0           # uncached tokens forgiven per ms waited (None: FCFS)
DEADLINE = 5000.0      # ms waited after which a request goes first (FCFS)
SMALL = 2048           # uncached tokens at or below which a request always goes first
URGENT_SJF = False      # order overdue requests by size instead of arrival
TIERS = False           # evict prompt blocks of multi-turn sessions last
BETA = 0.5              # weight of total prompt size (cache held while decoding) in the score
PROTECT = True          # protect blocks of sessions with a waiting request


def _bucket(g):
    b = 0
    while b < 8 and g > 1000 * (4 ** b):
        b += 1
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}           # id -> session, insertion-ordered: oldest idle first
        self.idle2 = {}          # same, for the tier evicted last
        self.sess_reqs = {}      # session -> its first request id, or True once it has had two
        self.sess_depths = {}    # session -> set of cached prompt-block depths
        self.block_info = {}     # id -> (session, depth)
        self.waiting_sessions = set()
        self.n_protect_fallbacks = 0
        self.n_reordered = 0
        self.gaps = [0] * 9
        self.prev = {}
        self.n_preempt = 0
        self.adm = [[0, 0.0, 0.0, 0] for _ in range(4)]  # count, sum wait, max wait, sum prompt
        self.run_hist = [0] * 9

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        r = self.sess_reqs.get(s)
        if r is None:
            self.sess_reqs[s] = block.request
        elif r is not True and r != block.request:
            self.sess_reqs[s] = True  # session has had two or more requests
        if block.is_output:
            return
        d = self.sess_depths.get(s)
        if d is None:
            d = self.sess_depths[s] = set()
        d.add(block.depth)
        self.block_info[block.id] = (s, block.depth)

    def on_idle(self, block, now):
        # precious tier: prompt blocks of sessions that have come back before
        if TIERS and not block.is_output and self.sess_reqs.get(block.session) is True:
            self.idle2[block.id] = block.session
        else:
            self.idle[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle2.pop(block.id, None)
        if was_idle and block.idle_since is not None:
            self.gaps[_bucket(now - block.idle_since)] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle2.pop(block.id, None)
        info = self.block_info.pop(block.id, None)
        if info is not None:
            d = self.sess_depths.get(info[0])
            if d is not None:
                d.discard(info[1])

    def select_victims(self, n, now):
        """Cheap tier then the rest, each LRU, skipping sessions with a waiting
        request unless nothing else is left."""
        victims = []
        protect = self.waiting_sessions if PROTECT else ()
        held = []
        for tier in (self.idle, self.idle2):
            for bid, s in tier.items():
                if s in protect:
                    held.append(bid)
                    continue
                victims.append(bid)
                if len(victims) >= n:
                    return victims
        if len(victims) < n:
            self.n_protect_fallbacks += 1
            victims.extend(held[:n - len(victims)])
        return victims

    # ---- queue ----
    def cached_tokens(self, session, prompt_tokens):
        d = self.sess_depths.get(session)
        if not d:
            return 0
        k = 0
        while k in d:
            k += 1
        return min(k * self.block_size, prompt_tokens)

    def _track(self, waiting, running, now):
        cur = {}
        for w in waiting:
            cur[w.request] = w
            if w.preempted and w.request not in self.prev:
                self.n_preempt += 1
        for r, w in self.prev.items():
            if r not in cur:
                b = 0 if w.prompt_tokens < 512 else 1 if w.prompt_tokens < 4096 else 2 if w.prompt_tokens < 16384 else 3
                a = self.adm[b]
                a[0] += 1
                wt = now - w.first_seen
                a[1] += wt
                if wt > a[2]:
                    a[2] = wt
                a[3] += w.prompt_tokens
        self.prev = cur
        self.run_hist[min(running, 32) // 4] += 1

    def order(self, waiting, running, now):
        self._track(waiting, running, now)
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1 or AGING is None:
            return list(range(len(waiting)))
        small, urgent, scores = [], [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            unc = w.prompt_tokens - self.cached_tokens(w.session, w.prompt_tokens)
            if unc <= SMALL:
                small.append((unc, i))
            elif age > DEADLINE:
                urgent.append((unc if URGENT_SJF else w.first_seen, i))
            else:
                scores.append((unc + BETA * w.prompt_tokens - AGING * age, i))
        small.sort()
        urgent.sort()
        scores.sort()
        out = [i for _, i in small] + [i for _, i in urgent] + [i for _, i in scores]
        if out[0] != 0:
            self.n_reordered += 1
        return out

    def stats(self):
        return {"protect_fallbacks": self.n_protect_fallbacks,
                "reordered": self.n_reordered,
                "idle_gap_buckets_1s_x4": self.gaps,
                "preempted": self.n_preempt,
                "running_hist_by4": self.run_hist,
                "admit_lt512_lt4k_lt16k_ge16k": [
                    [a[0], round(a[1] / max(a[0], 1)), round(a[2]), round(a[3] / max(a[0], 1))]
                    for a in self.adm]}
