"""Joint policy: value-aware eviction plus FCFS admission.

Eviction: generated-token blocks go first (never reused). Prompt blocks are
ranked by a key fixed when they turn idle: the time they turned idle, pushed
later for blocks that were reused (shared prefixes) and for sessions that
have already come back (multi-turn), so one-shot tails go before them.
"""
import heapq
import math

from kvpolicy.api import Policy as Base

HIT_BONUS = 100000.0  # ms per log2(1+hits) added to a reused block's key
MULTI_BONUS = 300000.0
AGE_LIMIT = 1500.0   # ms waiting after which a request is served in arrival order   # ms added for blocks of sessions seen in >= 2 requests


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}      # session -> set of request ids (capped)
        self.n_hits = 0
        self.n_idle_hits = 0
        self.hit_gap = []        # idle duration before an idle hit, sampled
        self.out_blocks = 0
        self.prompt_blocks = 0
        self.reorders = 0

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        if block.hits:
            k += HIT_BONUS * math.log2(1 + block.hits)
        s = block.session
        if s is not None and len(self.sess_reqs.get(s, ())) >= 2:
            k += MULTI_BONUS
        return k

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks += 1
        else:
            self.prompt_blocks += 1
        s = block.session
        if s is not None:
            reqs = self.sess_reqs.get(s)
            if reqs is None:
                self.sess_reqs[s] = {block.request}
            elif len(reqs) < 3:
                reqs.add(block.request)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hits += 1
        if was_idle:
            self.n_idle_hits += 1
            if block.idle_since is not None and len(self.hit_gap) < 20000:
                self.hit_gap.append(now - block.idle_since)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        # Estimated work to first token: a returning session's prompt is mostly
        # cached. Shortest estimated work first; requests that have waited
        # longer than AGE_LIMIT ms keep arrival order ahead of everything.
        if len(waiting) < 2:
            return [0] if waiting else []
        self.reorders += 1
        sr = self.sess_reqs

        def cost(i):
            w = waiting[i]
            if w.preempted or now - w.first_seen > AGE_LIMIT:
                return (0, w.first_seen)
            est = w.prompt_tokens
            if w.session is not None and w.session in sr:
                est *= 0.1
            return (1, est)
        return sorted(range(len(waiting)), key=cost)

    def stats(self):
        g = sorted(self.hit_gap)
        q = (lambda p: round(g[int(p * (len(g) - 1))], 1)) if g else (lambda p: None)
        multi = sum(1 for r in self.sess_reqs.values() if len(r) >= 2)
        return {
            "hits": self.n_hits, "idle_hits": self.n_idle_hits,
            "gap_p10": q(0.1), "gap_p50": q(0.5), "gap_p90": q(0.9), "gap_p99": q(0.99),
            "out_blocks": self.out_blocks, "prompt_blocks": self.prompt_blocks,
            "sessions": len(self.sess_reqs), "multi_sessions": multi,
        }
