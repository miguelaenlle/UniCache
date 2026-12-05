"""Deadline-aware admission plus session-aware eviction.

Queue: a request whose wait already exceeds the 2 s TTFT target cannot count
towards goodput, so requests that can still make it go first (cheapest
estimated prefill first, with credit for time waited), and late ones are held
back while any fresh one waits.
Cache: generated-token blocks are never reused, so they go first. Prompt
blocks leave in idle order, but a session that has already come back is
likely to come back again, so its blocks count as idle `bonus_ms` later per
earlier turn (up to `max_turns`).
"""
import heapq
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

DEADLINE_MS = 2000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # output blocks, oldest idle first
        self.heap = []  # prompt blocks: (key, seq, id, stamp)
        self.idle = {}  # prompt block id -> stamp of its live heap entry
        self.seq = 0
        self.sess_blocks = {}  # session -> {depth: cached prompt blocks at that depth}
        self.sess_prefix = {}  # session -> 1 + deepest cached prompt block (heads may be shared)
        self.sess_req = {}  # session -> latest request seen computing blocks
        self.sess_turns = defaultdict(int)  # session -> requests seen
        self.first_len = {}  # session -> blocks computed by its first request
        self.short_blocks = params.get("short_blocks", 32)
        self.short_w = params.get("short_w", 0.4)
        self.hold_late = params.get("hold_late", True)
        self.age_w = params.get("age_w", 1.5)  # prompt tokens of priority per ms waited
        self.ms_per_token = params.get("ms_per_token", 0.25)  # prior; replaced by margin * fitted cost
        self.bonus_ms = params.get("bonus_ms", 10000.0)
        self.max_turns = params.get("max_turns", 4)
        self.m = defaultdict(float)  # measurements for stats()
        self.last_pass = None
        self.prev_miss = {}  # request -> estimated uncached tokens, last pass
        self.fit = [0, 0.0, 0.0, 0.0, 0.0]  # n, sum x, sum y, sum xx, sum xy
        self.margin = params.get("margin", 2.5)  # cutoff cost / fitted prefill cost

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if self.sess_turns.get(s) == 1 and self.sess_req.get(s) == block.request:
            self.first_len[s] = block.depth + 1
        if self.sess_req.get(s) != block.request:
            if self.sess_turns[s] == 1:
                self.m["ret_b%d" % min(self.first_len.get(s, 0) // 32, 8)] += 1
            self.sess_req[s] = block.request
            self.sess_turns[s] += 1
        if block.is_output or s is None:
            return
        depths = self.sess_blocks.get(s)
        if depths is None:
            depths = self.sess_blocks[s] = {}
        depths[block.depth] = depths.get(block.depth, 0) + 1
        if block.depth + 1 > self.sess_prefix.get(s, 0):
            self.sess_prefix[s] = block.depth + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        turns = min(self.sess_turns.get(block.session, 1), self.max_turns + 1) - 1
        if not turns:
            if block.hits:
                turns = 1
            elif self.first_len.get(block.session, 0) < self.short_blocks:
                turns = self.short_w  # short first prompts come back far more often
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (now + self.bonus_ms * turns, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        m = self.m
        m["evicted"] += 1
        m["evicted_out"] += block.is_output
        s = block.session
        if block.is_output or s is None:
            return
        depths = self.sess_blocks.get(s)
        if depths is None:
            return
        c = depths.get(block.depth, 0) - 1
        if c > 0:
            depths[block.depth] = c
            return
        depths.pop(block.depth, None)
        if not depths:
            del self.sess_blocks[s]
            self.sess_prefix.pop(s, None)
        elif block.depth + 1 == self.sess_prefix.get(s, 0):
            self.sess_prefix[s] = max(depths) + 1

    def select_victims(self, n, now):
        out = list(islice(self.idle_out, n))
        heap, idle = self.heap, self.idle
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]  # not chosen twice; on_evicted will find it gone
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sp = self.sess_prefix
        fresh, late = [], []
        if self.last_pass is not None:
            self._learn(waiting, now - self.last_pass)
        self.last_pass = now
        prev_miss = self.prev_miss = {}
        cost = self.ms_per_token
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            cached = sp.get(w.session, 0) * bs if w.session is not None else 0
            miss = max(w.prompt_tokens - cached, 0)
            prev_miss[w.request] = miss
            if age + cost * miss < DEADLINE_MS:
                fresh.append((miss - self.age_w * age, w.first_seen, i))
            else:
                late.append((w.first_seen, i))
        fresh.sort()
        if self.hold_late and fresh:
            return [t[-1] for t in fresh]
        late.sort()
        return [t[-1] for t in fresh] + [t[-1] for t in late]

    def _learn(self, waiting, dt):
        """Fit pass time = base + b * prompt tokens admitted, by least squares.
        Requests that left the queue since the last pass were admitted by it."""
        if dt >= 5000:  # idle gap, not a pass
            return
        cur = {w.request for w in waiting}
        x = sum(t for r, t in self.prev_miss.items() if r not in cur)
        f = self.fit
        f[0] += 1
        f[1] += x
        f[2] += dt
        f[3] += x * x
        f[4] += x * dt
        if f[0] % 256 == 0:
            n, sx, sy, sxx, sxy = f
            den = n * sxx - sx * sx
            if den > 0:
                b = (n * sxy - sx * sy) / den
                self.ms_per_token = min(max(self.margin * b, 0.05), 2.0)

    def stats(self):
        hist = defaultdict(int)
        for t in self.sess_turns.values():
            hist[min(t, 30)] += 1
        d = {k: round(v, 1) for k, v in self.m.items()}
        d["sessions_by_turns"] = dict(sorted(hist.items()))
        first = defaultdict(int)
        for s, p in self.first_len.items():
            first["all_b%d" % min(p // 32, 8)] += 1
        d.update(first)
        d["ms_per_token"] = round(self.ms_per_token, 4)
        return d
