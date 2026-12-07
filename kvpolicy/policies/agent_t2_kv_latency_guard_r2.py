"""Class-weighted LRU.

Each idle block gets key = time it turned idle + a bonus for its class, and
the smallest key is evicted. Classes:
  output      generated tokens, never reused: evicted first
  cold        prompt block never hit, from a session seen only once
  session     prompt block never hit, from a session with several requests
  hot         prompt block that has been hit before (shared or older prefix)
The bonuses are in ms, so a valuable block still ages out eventually.
"""
import heapq
import math

from kvpolicy.api import Policy as Base

OUTPUT = -1e12
COLD = 0.0
SESSION = 50_000.0
HOT = 75_000.0
HOT_MANY = 120_000.0
HOT_PER_LOG_HIT = 0.0
DEPTH_W = 0.0  # ms of bonus lost per block of depth
ORPHANS = False


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sessions = {}  # session -> [last request, number of requests]
        self.ev = [0, 0, 0, 0]
        self.gaps = [0] * 20  # inter-request gap within a session, 10 s bins
        self.reuse = [0] * 20  # idle-to-hit time of idle blocks, 10 s bins
        self.reuse_first = [0] * 20  # same, first hit only
        self.idle_at = {}
        self.t_end = 0.0
        self.chain = {}  # session -> depth -> {id: stamp} of idle prompt blocks
        self.orphaned = 0
        self.evicted_hash = {}
        self.ev_class = [0, 0, 0]  # cold, session, hot
        self.regret = [0, 0, 0]
        self.regret_gap = [[0] * 10 for _ in range(3)]

    def on_cached(self, block, now):
        e = self.evicted_hash.pop(block.hash, None)
        if e is not None:
            self.regret[e[0]] += 1
            self.regret_gap[e[0]][min(int((now - e[1]) // 10_000), 9)] += 1
        if not block.is_output and block.session is not None:
            s = self.sessions.get(block.session)
            if s is None:
                self.sessions[block.session] = [block.request, 1, now]
            elif s[0] != block.request:
                gap = now - s[2]
                self.gaps[min(int(gap // 10_000), 19)] += 1
                s[0] = block.request
                s[1] += 1
                s[2] = now

    def key(self, block, now):
        if block.is_output:
            return OUTPUT + now
        bonus = COLD
        if block.hits:
            bonus = HOT_MANY if block.hits >= 3 else HOT
        s = self.sessions.get(block.session)
        if s is not None and s[1] > 1 and SESSION > bonus:
            bonus = SESSION
        return now + bonus

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))
        if ORPHANS and not block.is_output and block.session is not None:
            ch = self.chain.get(block.session)
            if ch is None:
                ch = self.chain[block.session] = {}
            ch.setdefault(block.depth, {})[block.id] = (block.stamp, block.request)

    def _unchain(self, block):
        if block.is_output or block.session is None:
            return
        ch = self.chain.get(block.session)
        if ch is None:
            return
        level = ch.get(block.depth)
        if level is not None:
            level.pop(block.id, None)
            if not level:
                del ch[block.depth]
                if not ch:
                    del self.chain[block.session]

    def _orphan_below(self, block, now):
        """Blocks of the same session deeper than an evicted prompt block can
        no longer be reached by prefix matching: evict them next."""
        ch = self.chain.get(block.session)
        if ch is None:
            return
        d = block.depth + 1
        idle, req = self.idle, block.request
        while d in ch:
            found = False
            for bid, (stamp, r) in ch[d].items():
                if r == req and idle.get(bid) == stamp:
                    found = True
                    self.seq += 1
                    self.orphaned += 1
                    heapq.heappush(self.heap, (OUTPUT + now, self.seq, bid, stamp))
            if not found:
                break
            d += 1

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self._unchain(block)
        self.t_end = now
        if was_idle and block.idle_since is not None:
            b = min(int((now - block.idle_since) // 10_000), 19)
            self.reuse[b] += 1
            if block.hits <= 1:
                self.reuse_first[b] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            if block.hits:
                c = 2
            else:
                s = self.sessions.get(block.session)
                c = 1 if s is not None and s[1] > 1 else 0
            self.evicted_hash[block.hash] = (c, now)
            self.ev_class[c] += 1
        if ORPHANS and not block.is_output and block.session is not None:
            self._unchain(block)
            self._orphan_below(block, now)
        if block.is_output:
            self.ev[0] += 1
        elif block.hits:
            self.ev[3] += 1
        else:
            self.ev[1] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        multi = sum(1 for s in self.sessions.values() if s[1] > 1)
        hist = {}
        for s in self.sessions.values():
            k = min(s[1], 30)
            hist[k] = hist.get(k, 0) + 1
        return {"ev_class": self.ev_class, "regret": self.regret,
                "regret_gap": self.regret_gap, "gaps_10s": self.gaps, "reuse_10s": self.reuse,
                "reuse_first_10s": self.reuse_first, "t_end": self.t_end,
                "requests_per_session": sorted(hist.items()),
                "evicted_out_cold_hot": [self.ev[0], self.ev[1], self.ev[3]],
                "sessions": len(self.sessions), "multi_sessions": multi}
