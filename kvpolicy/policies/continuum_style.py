"""Continuum-style joint policy, written for this interface from the description of
Continuum (Li et al., arXiv 2511.02230: KV cache time-to-live plus program-level first
come, first served). It is our reading of the paper, not the authors' code.

Retention. When a session's request ends, its cached prompt blocks are pinned until
now + TTL. As in the paper, TTL maximizes  P(gap <= ttl) * benefit - cost_weight * ttl  over
the gaps seen so far (and ttl = 0, no pin), where benefit = recent mean queueing delay +
the time to recompute the session's cached prompt, in seconds. cost_weight = 1 is the
paper's rule. Until MIN_GAPS gaps have been seen the gap distribution is taken as Exp(1 s).

Eviction order. Generated-token blocks first (never reused in these replays; an adaptation),
then unpinned idle blocks, least recently idle session first, then pinned blocks, latest
started session first: under memory pressure the paper unpins the program that arrived last.

Queue. Preempted requests, then requests of sessions pinned within their TTL, then
everything else by when its session started (program-level first come, first served).

Differences from the paper that this interface or these traces force:
  - a pin is given when the session is likely to return (share of sessions with k requests
    that sent another, learned online, at least P_RETURN_MIN); the paper pins exactly when a
    turn ends in a tool call, which these traces do not record;
  - one gap history for all sessions; the paper keeps one per tool name;
  - the paper's eta factor is taken as 1.
"""
import bisect
import math
from collections import OrderedDict, deque

from kvpolicy.api import Policy as Base

MIN_GAPS = 100          # the paper's K
MAX_GAPS = 2000
P_RETURN_MIN = 0.5
WAIT_WINDOW = 200
CANDIDATES = 64         # TTL candidates: this many quantiles of the gap history


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, cost_weight=1.0, prefill_tokens_per_s=20000.0, output_first=True, **params):
        super().__init__(capacity_blocks, block_size)
        self.cost = float(cost_weight)
        self.prefill_rate = float(prefill_tokens_per_s)
        self.output_first = bool(output_first)
        self.out_idle = {}                 # idle generated-token blocks, oldest first
        self.idle = OrderedDict()          # session key -> {block id: None}, least recently idle session first
        self.key_of = {}                   # idle prompt block id -> session key
        self.pin = {}                      # session -> pin expiry (ms)
        self.turns = {}                    # session -> requests seen
        self.last_req = {}                 # session -> latest request id
        self.last_end = {}                 # session -> when its latest request ended
        self.started = {}                  # session -> order of first appearance
        self.reach = {}                    # k -> sessions that reached k requests
        self.gaps = []                     # sorted gaps (s) between a session's requests
        self.gap_fifo = deque()
        self.waits = deque(maxlen=WAIT_WINDOW)  # recent queueing delays (s)
        self.queued = {}                   # request -> first seen (ms), while it waits
        self.c = {"pins": 0, "no_pin": 0, "pinned_evicted": 0, "returns_in_ttl": 0, "returns_after_ttl": 0, "ttl_sum_s": 0.0}

    # ---- what the policy learns -------------------------------------------------
    def p_return(self, k):
        return (self.reach.get(k + 1, 0) + 1.0) / (self.reach.get(k, 0) + 2.0)

    def ttl_s(self, benefit_s):
        """argmax over ttl of P(gap <= ttl) * benefit - cost * ttl; 0 means no pin."""
        if benefit_s <= 0:
            return 0.0
        if len(self.gaps) < MIN_GAPS:  # Exp(1 s) gaps: maximize (1 - exp(-t)) * b - c * t
            return math.log(benefit_s / self.cost) if benefit_s > self.cost else 0.0
        n = len(self.gaps)
        best, best_ttl = 0.0, 0.0
        for j in range(1, CANDIDATES + 1):
            i = min(n - 1, j * n // CANDIDATES - 1)
            ttl = self.gaps[i]
            value = (i + 1) / n * benefit_s - self.cost * ttl
            if value > best:
                best, best_ttl = value, ttl
        return best_ttl

    # ---- cache --------------------------------------------------------------------
    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output or self.last_req.get(s) == block.request:
            return
        self.last_req[s] = block.request
        k = self.turns[s] = self.turns.get(s, 0) + 1
        self.reach[k] = self.reach.get(k, 0) + 1
        self.started.setdefault(s, len(self.started))
        end = self.last_end.get(s)
        if end is not None:
            gap = (now - end) / 1000.0
            self.c["returns_in_ttl" if self.pin.get(s, 0.0) >= now else "returns_after_ttl"] += 1
            bisect.insort(self.gaps, gap)
            self.gap_fifo.append(gap)
            if len(self.gap_fifo) > MAX_GAPS:
                del self.gaps[bisect.bisect_left(self.gaps, self.gap_fifo.popleft())]

    def on_idle(self, block, now):
        if block.is_output and self.output_first:
            self.out_idle[block.id] = None
            return
        s = block.session
        key = s if s is not None else ("r", block.request)
        group = self.idle.get(key)
        if group is None:
            group = self.idle[key] = {}
        else:
            self.idle.move_to_end(key)
        group[block.id] = None
        self.key_of[block.id] = key
        if s is not None and self.last_end.get(s) != now:  # the session's request has just ended
            self.last_end[s] = now
            self.pin.pop(s, None)
            if self.p_return(self.turns.get(s, 1)) >= P_RETURN_MIN:
                wait = sum(self.waits) / len(self.waits) if self.waits else 0.0
                # blocks of this request turn idle one by one; the session's context is about its deepest block
                reload = (block.depth + 1) * self.block_size / self.prefill_rate
                ttl = self.ttl_s(wait + reload)
                if ttl > 0:
                    self.pin[s] = now + ttl * 1000.0
                    self.c["pins"] += 1
                    self.c["ttl_sum_s"] += ttl
                else:
                    self.c["no_pin"] += 1

    def _forget(self, block):
        if self.out_idle.pop(block.id, 0) is None:
            return
        key = self.key_of.pop(block.id, None)
        if key is not None:
            group = self.idle.get(key)
            if group is not None:
                group.pop(block.id, None)
                if not group:
                    del self.idle[key]

    def on_hit(self, block, now, was_idle):
        self._forget(block)

    def on_evicted(self, block, now):
        self._forget(block)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        pinned = []
        for key, group in self.idle.items():
            if len(victims) >= n:
                return victims
            if self.pin.get(key, 0.0) > now:
                pinned.append((-self.started.get(key, 0), key))
                continue
            for bid in group:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        for _, key in sorted(pinned):  # the session that started last loses its pin first
            for bid in self.idle[key]:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
                self.c["pinned_evicted"] += 1
        return victims

    # ---- queue --------------------------------------------------------------------
    def order(self, waiting, running, now):
        here = set()
        keys = []
        for i, w in enumerate(waiting):
            here.add(w.request)
            self.queued.setdefault(w.request, w.first_seen)
            s = w.session
            if s is not None:
                self.started.setdefault(s, len(self.started))
            tier = 0 if w.preempted else 1 if (s is not None and self.pin.get(s, 0.0) > now) else 2
            keys.append((tier, self.started.get(s, 1 << 60), i))
        for request in [r for r in self.queued if r not in here]:  # admitted since the last call
            self.waits.append((now - self.queued.pop(request)) / 1000.0)
        return sorted(range(len(waiting)), key=lambda i: keys[i])

    def stats(self):
        c = dict(self.c)
        c["mean_ttl_s"] = round(c.pop("ttl_sum_s") / c["pins"], 1) if c["pins"] else 0.0
        return c | {"gaps_seen": len(self.gap_fifo), "mean_wait_s": round(sum(self.waits) / len(self.waits), 2) if self.waits else 0.0,
                    "p_return_after_1": round(self.p_return(1), 3), "p_return_after_2": round(self.p_return(2), 3)}
