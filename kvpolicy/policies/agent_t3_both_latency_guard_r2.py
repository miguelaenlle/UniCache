"""Joint policy: cache-aware eviction, admission by expected service time with aging.

Eviction: generated-token blocks first (never reused), then prompt blocks by
the time they turned idle plus a bonus for blocks that look likely to be
reused (sessions that already had a second turn, prefixes needed before).
Smallest key goes first.

Admission: expected service time (output length predicted from the session's
earlier turns, else the running mean) minus time already waited. Requests of
the same arrival with no history keep first come first served order.
"""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base

SESSION_BONUS_MS = 200000.0   # blocks of sessions that already had 2+ requests
DEMAND_BONUS_MS = 200000.0   # prefixes that an earlier request needed too
ITL_MS = 20.0                # rough decode time per generated token
AGE = 0.45               # ms of priority gained per ms waited
DEADLINE_MS = 1e12      # past this wait a request goes ahead of everyone newer
EWMA = 0.5                  # weight of the newest turn in a session's output estimate


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle generated-token blocks, oldest first
        self.heap = []       # (key, seq, id, stamp) for idle prompt blocks
        self.live = {}       # id -> stamp of the live heap entry
        self.seq = 0
        self.demand = {}     # prefix hash -> times a request needed it
        self.sess_req = {}   # session -> [first request, multi-turn?]
        # session -> [ewma of finished outputs (blocks) or None, last request, its output blocks]
        self.sess_out = {}
        self.out_sum = 0
        self.out_n = 0
        self.known = 0
        self.order_calls = 0
        self.prunes = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output:
            if s is None:
                return
            so = self.sess_out.get(s)
            if so is None:
                self.sess_out[s] = [None, block.request, 1]
            elif so[1] == block.request:
                so[2] += 1
            else:
                self._fold(so)
                so[1] = block.request
                so[2] = 1
            return
        h = block.hash
        demand = self.demand
        demand[h] = demand.get(h, 0) + 1
        if len(demand) > 8 * self.capacity_blocks:
            self._prune()
        if s is not None:
            sr = self.sess_req.get(s)
            if sr is None:
                self.sess_req[s] = [block.request, False]
            elif not sr[1] and sr[0] != block.request:
                sr[1] = True

    def _prune(self):
        """Bound memory: forget the older half of prefixes and sessions."""
        self.prunes += 1
        for d in (self.demand, self.sess_req, self.sess_out):
            keep = len(d) // 2
            for k in list(islice(d, len(d) - keep)):
                del d[k]

    def _fold(self, so):
        c = so[2]
        self.out_sum += c
        self.out_n += 1
        so[0] = c if so[0] is None else (1 - EWMA) * so[0] + EWMA * c

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        bonus = 0.0
        if block.session is not None:
            sr = self.sess_req.get(block.session)
            if sr is not None and sr[1]:
                bonus += SESSION_BONUS_MS
        if self.demand.get(block.hash, 1) > 1:
            bonus += DEMAND_BONUS_MS
        self.seq += 1
        self.live[block.id] = block.stamp
        heapq.heappush(self.heap, (now + bonus, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if block.is_output:
            self.idle_out.pop(block.id, None)
            return
        self.demand[block.hash] = self.demand.get(block.hash, 0) + 1
        self.live.pop(block.id, None)

    def on_evicted(self, block, now):
        if block.is_output:
            self.idle_out.pop(block.id, None)
            return
        self.live.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, live = self.heap, self.live
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.order_calls += 1
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        mean = (self.out_sum + 14.0 * 20) / (self.out_n + 20)  # blocks, prior of 14
        scale = self.block_size * ITL_MS
        sess_out = self.sess_out
        keys = []
        for i, w in enumerate(waiting):
            pred = mean
            so = sess_out.get(w.session) if w.session is not None else None
            if so is not None:
                if so[1] != w.request:
                    e = so[0]
                    c = so[2]
                    pred = c if e is None else (1 - EWMA) * e + EWMA * c
                elif so[0] is not None:
                    pred = so[0]
            wait = now - w.first_seen
            if wait > DEADLINE_MS:
                keys.append((-1e18, w.first_seen, i))  # overdue: first come first served
            else:
                keys.append((pred * scale - AGE * wait, w.first_seen, i))
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        return {
            "finished_outputs": self.out_n,
            "mean_out_blocks": round(self.out_sum / self.out_n, 2) if self.out_n else None,
            "sessions": len(self.sess_req),
            "demand_entries": len(self.demand),
            "prunes": self.prunes,
        }
