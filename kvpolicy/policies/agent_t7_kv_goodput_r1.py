"""Evict blocks that cannot be reused first, then least recently used.

Eviction order:
  1. output blocks (follow-up prompts never contain generated text);
  2. dead prompt blocks: ones the session's next request did not reuse (its
     prompt diverged there, or an earlier block was missing), and ones deeper
     than a block of the same session that was just evicted (a prefix match
     stops at the first missing block, so they are unreachable);
  3. everything else, least recently idle first (tail of a prompt before its
     head, as the engine releases them).
"""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}        # idle output blocks, oldest first
        self.dead = {}       # idle prompt blocks that cannot be reused, oldest first
        self.live = {}       # other idle prompt blocks: id -> stamp
        self.heap = []       # (idle time, seq, id, stamp) over live blocks
        self.seq = 0
        self.owner = {}      # idle prompt block id -> (session, stamp)
        self.sess_idle = {}  # session -> {id: None} of its idle prompt blocks
        self.sdepth = {}     # session -> max-heap of (-depth, id, stamp) of idle blocks
        self.lh = {}         # id -> last hit time
        self.burst = {}      # session -> time of its latest hit
        self.seen_req = set()
        self.n_diverged = 0
        self.n_orphaned = 0
        self.hit_sess = {}
        self.mark_diverged = True
        self.tail = 32
        self.bonus = 3000.0
        self.batch = {}
        self.par_none = self.par_same = self.par_other = self.par_root = 0

    def _kill(self, bid):
        if self.live.pop(bid, None) is not None:
            self.dead[bid] = None
            return True
        return False

    def on_cached(self, block, now):
        r = block.request
        if block.is_output or r in self.seen_req:
            return
        # First block computed by a new request: its prefix hits are done, so
        # any idle block of the session it did not touch is off its path.
        self.seen_req.add(r)
        s = block.session
        if block.depth > 0:
            hs = self.hit_sess.get(block.depth - 1)
            if hs is None or hs[1] < now - 5000:
                self.par_none += 1
            elif hs[0] == s:
                self.par_same += 1
            else:
                self.par_other += 1
        else:
            self.par_root += 1
        idle = self.sess_idle.get(s)
        if not idle or not self.mark_diverged:
            return
        b = self.burst.get(s)
        lh = self.lh
        for bid in idle:
            if lh.get(bid) != b and self._kill(bid):
                self.n_diverged += 1

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output:
            self.out[bid] = None
            return
        s = block.session
        bt = self.batch.get(s)
        if bt is None or bt[0] != now:
            bt = self.batch[s] = (now, block.depth)  # the tail is released first
        key = now if bt[1] - block.depth < self.tail else now + self.bonus
        self.seq += 1
        self.live[bid] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, bid, block.stamp))
        self.owner[bid] = (s, block.stamp)
        d = self.sess_idle.get(s)
        if d is None:
            d = self.sess_idle[s] = {}
            self.sdepth[s] = []
        d[bid] = None
        heapq.heappush(self.sdepth[s], (-block.depth, bid, block.stamp))

    def _forget(self, bid):
        self.live.pop(bid, None)
        self.dead.pop(bid, None)
        o = self.owner.pop(bid, None)
        if o is not None:
            s = o[0]
            d = self.sess_idle[s]
            d.pop(bid, None)
            if not d:
                del self.sess_idle[s]
                del self.sdepth[s]
        return o

    def on_hit(self, block, now, was_idle):
        if block.is_output:
            self.out.pop(block.id, None)
            return
        self.lh[block.id] = now
        self.burst[block.session] = now
        self.hit_sess[block.depth] = (block.session, now)
        if was_idle:
            self._forget(block.id)

    def on_evicted(self, block, now):
        bid = block.id
        if block.is_output:
            self.out.pop(bid, None)
            return
        self.lh.pop(bid, None)
        o = self._forget(bid)
        if o is None:
            return
        h = self.sdepth.get(o[0])
        if not h:
            return
        owner, depth = self.owner, -block.depth
        while h:
            nd, b2, st = h[0]
            if owner.get(b2, (None, None))[1] != st:
                heapq.heappop(h)  # stale
            elif nd < depth:
                heapq.heappop(h)
                if self._kill(b2):
                    self.n_orphaned += 1
            else:
                break

    def select_victims(self, n, now):
        victims = []
        for q in (self.out, self.dead):
            if len(victims) >= n:
                break
            victims.extend(islice(q, n - len(victims)))
        heap, live = self.heap, self.live
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                victims.append(bid)
        return victims

    def stats(self):
        return {"diverged": self.n_diverged, "orphaned": self.n_orphaned,
                "par_none": self.par_none, "par_same": self.par_same,
                "par_other": self.par_other, "par_root": self.par_root}
