"""Tiered eviction: output blocks, then dead prompt blocks, then live blocks.

A prompt block is dead when a later request of the same session diverged from
it: the new request computed a block at the same or a smaller depth, so the old
block (and everything after it) can no longer be a prefix match for that
session. Live blocks are ranked when they turn idle by idle time plus a bonus
for sessions that have already run many turns (they are likely to return),
deepest block first within a session.
"""
import heapq
import math
from itertools import islice

from kvpolicy.api import Policy as Base

TURN_BONUS_MS = 6000.0
SIZE_BONUS_MS = 3000.0
DEPTH_COST_MS = 1e-3
EXPIRE_MULT = 2.5
MIN_GAP_MS = 5000.0
GAP_EWMA = 0.5
GAP_WEIGHT = 0.5
DEFAULT_GAP_MS = 10000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}    # idle output blocks
        self.dead = {}   # idle dead prompt blocks
        self.live = {}   # idle live prompt block id -> stamp of its heap entry
        self.heap = []
        self.seq = 0
        self.cached = set()
        self.is_dead = set()
        self.sess_req = {}     # session -> last request seen computing blocks
        self.sess_blocks = {}  # session -> [(depth, id)] of its current prompt
        self.sess_turns = {}
        self.sess_last = {}    # session -> when its last prompt block went idle
        self.sess_gap = {}     # session -> smoothed idle-to-next-request gap
        self.expired = {}      # idle blocks of sessions long overdue
        self.exp_heap = []     # (deadline, idle time, session)
        self.st = {"dead_marked": 0, "dead_hit": 0, "new_req": 0,
                   "expired_sessions": 0, "expired_blocks": 0,
                   "expired_hit": 0}

    def on_cached(self, block, now):
        bid = block.id
        self.cached.add(bid)
        s = block.session
        if block.is_output or s is None:
            return
        blocks = self.sess_blocks.get(s)
        if blocks is None:
            self.sess_blocks[s] = [(block.depth, bid)]
            self.sess_req[s] = block.request
            self.sess_turns[s] = 1
            return
        if self.sess_req[s] != block.request:
            self.sess_req[s] = block.request
            self.sess_turns[s] += 1
            self.st["new_req"] += 1
            last = self.sess_last.get(s)
            if last is not None:
                g = now - last
                pg = self.sess_gap.get(s)
                self.sess_gap[s] = g if pg is None else GAP_EWMA * g + (1 - GAP_EWMA) * pg
            d = block.depth
            keep = []
            for bd, b in blocks:
                if bd < d:
                    keep.append((bd, b))
                elif b in self.cached and b not in self.is_dead:
                    self.is_dead.add(b)
                    self.st["dead_marked"] += 1
                    if self.live.pop(b, None) is not None:
                        self.dead[b] = None
            blocks = keep
            self.sess_blocks[s] = blocks
        blocks.append((block.depth, bid))

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output:
            self.out[bid] = None
        elif bid in self.is_dead:
            self.dead[bid] = None
        else:
            s = block.session
            t = self.sess_turns.get(s, 1)
            key = (now + TURN_BONUS_MS * math.log2(t)
                   - GAP_WEIGHT * self.sess_gap.get(s, DEFAULT_GAP_MS)
                   + SIZE_BONUS_MS * math.log2(max(1, len(self.sess_blocks.get(s, ()))) / 64.0)
                   - block.depth * DEPTH_COST_MS)
            if s is not None and self.sess_last.get(s) != now:
                self.sess_last[s] = now
                gap = max(self.sess_gap.get(s, DEFAULT_GAP_MS), MIN_GAP_MS)
                heapq.heappush(self.exp_heap, (now + EXPIRE_MULT * gap, now, s))
            self.seq += 1
            self.live[bid] = block.stamp + 1
            heapq.heappush(self.heap, (key, self.seq, bid, block.stamp + 1))

    def on_hit(self, block, now, was_idle):
        bid = block.id
        if bid in self.is_dead:
            self.st["dead_hit"] += 1
        if self.expired.pop(bid, 0) is None:
            self.st["expired_hit"] += 1
        self.out.pop(bid, None)
        self.dead.pop(bid, None)
        self.live.pop(bid, None)

    def on_evicted(self, block, now):
        bid = block.id
        self.out.pop(bid, None)
        self.dead.pop(bid, None)
        self.live.pop(bid, None)
        self.expired.pop(bid, None)
        self.cached.discard(bid)
        self.is_dead.discard(bid)

    def select_victims(self, n, now):
        v = list(islice(self.out, n))
        if len(v) < n:
            v.extend(islice(self.dead, n - len(v)))
        heap, live = self.heap, self.live
        if len(v) < n:
            self._expire(now)
            v.extend(islice(self.expired, n - len(v)))
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                v.append(bid)
        return v

    def _expire(self, now):
        """Move idle blocks of sessions long overdue to the expired tier."""
        eh, live = self.exp_heap, self.live
        while eh and eh[0][0] < now:
            _, t, s = heapq.heappop(eh)
            if self.sess_last.get(s) != t:
                continue
            self.st["expired_sessions"] += 1
            for _, b in sorted(self.sess_blocks.get(s, ()), reverse=True):
                if live.pop(b, None) is not None:
                    self.expired[b] = None
                    self.st["expired_blocks"] += 1

    def stats(self):
        return self.st
