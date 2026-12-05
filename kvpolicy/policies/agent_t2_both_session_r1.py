"""Session-aware joint policy.

Eviction tiers, emptied in order:
  1. generated-token blocks (never reused), oldest first
  2. "cold" prompt blocks: sessions seen only once, never shared; deepest first
  3. "warm" prompt blocks: multi-turn sessions, or shared by other requests.
     Ranked by idle time plus a bonus that grows with log2(turns or hits), so
     long-running sessions and popular prefixes survive longer gaps.
Admission: requests of sessions already seen before (multi-turn) and preempted
requests first, FCFS; then first-turn requests shortest prompt first, with
aging so long prompts are not starved.
"""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}    # idle output blocks, oldest first
        self.cold = {}   # idle prompt blocks of not-yet-multi sessions
        self.cheap = []  # heap over cold: deepest block first
        self.warm = {}   # idle prompt blocks of multi-turn sessions / shared
        self.wheap = []  # heap over warm, see _warm
        self.seq = 0
        self.first_req = {}  # session -> first request id seen
        self.multi = set()   # sessions with >= 2 requests
        self.turns = {}      # session -> requests seen
        self.seen_req = set()
        self.turn_bonus = 50000.0      # ms of extra idle life per doubling of turns
        self.age_tokens_per_ms = 0.03  # aging of first-turn requests in the queue

    def _note(self, session, request):
        if session is None or request in self.seen_req:
            return
        self.seen_req.add(request)
        self.turns[session] = self.turns.get(session, 0) + 1
        if session in self.multi:
            return
        r = self.first_req.get(session)
        if r is None:
            self.first_req[session] = request
        elif r != request:
            self.multi.add(session)

    # ---- cache ----
    def on_cached(self, block, now):
        self._note(block.session, block.request)

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = block
        elif block.hits > 0 or block.session in self.multi:
            self._warm(block, now)
        else:
            self.cold[block.id] = block
            self.seq += 1
            heapq.heappush(self.cheap, (-block.depth, self.seq, block.id, block.stamp))
            if len(self.cheap) > 4 * len(self.cold) + 1024:
                self.cheap = [e for e in self.cheap
                              if e[2] in self.cold and self.cold[e[2]].stamp == e[3]]
                heapq.heapify(self.cheap)

    def _warm(self, block, t):
        s = block.session
        k = self.turns.get(s, 1) if s in self.multi else 0
        k = max(k, block.hits)
        self.warm[block.id] = block
        self.seq += 1
        heapq.heappush(self.wheap, (t + self.turn_bonus * math.log2(1 + k),
                                    self.seq, block.id, block.stamp))
        if len(self.wheap) > 4 * len(self.warm) + 1024:
            self.wheap = [e for e in self.wheap
                          if e[2] in self.warm and self.warm[e[2]].stamp == e[3]]
            heapq.heapify(self.wheap)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def _drop(self, bid):
        if self.out.pop(bid, None) is None and self.cold.pop(bid, None) is None:
            self.warm.pop(bid, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        multi, cold, heap = self.multi, self.cold, self.cheap
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            b = cold.get(bid)
            if b is None or b.stamp != stamp:
                continue
            del cold[bid]
            if b.session in multi:  # session turned multi-turn since
                self._warm(b, b.idle_since)
            else:
                victims.append(bid)
        warm, heap = self.warm, self.wheap
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            b = warm.get(bid)
            if b is None or b.stamp != stamp:
                continue
            del warm[bid]
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        multi = self.multi
        hi, lo = [], []
        for i, w in enumerate(waiting):
            self._note(w.session, w.request)
            if w.preempted or w.session in multi:
                hi.append(i)
            else:
                lo.append(i)
        if len(lo) > 1:
            age = self.age_tokens_per_ms
            lo.sort(key=lambda i: waiting[i].prompt_tokens
                    - age * (now - waiting[i].first_seen))
        return hi + lo

    def stats(self):
        return {"multi_sessions": len(self.multi), "sessions": len(self.first_req),
                "idle_warm": len(self.warm), "idle_cold": len(self.cold)}
