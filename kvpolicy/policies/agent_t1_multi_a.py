"""Output blocks first, then cold, then stale warm, then warm by turn-boosted recency.

Output blocks are never reused (a follow-up prompt never contains generated
text), so they go first, oldest first. A prompt block is cold if its session
has made only one request so far and the block was never hit: such sessions
often do not return. Cold blocks go next, oldest first. Every other prompt
block is warm and kept in a heap keyed by idle time plus a bonus that grows
with the log of the number of requests its session has sent (capped):
sessions that keep going are kept sticky instead of every session getting a
coin flip, without crushing the mid-length sessions. A warm block idle longer
than STALE_MS loses its bonus and goes before the heap, oldest first: the
return hazard falls sharply with idle time, so a long-idle long session is
worth less than any freshly idled one.
"""
import heapq
import math
from itertools import islice

from kvpolicy.api import Policy as Base

TIME_EDGES = (1000, 10000, 60000, 300000)  # ms
TIME_LABELS = ("<1s", "1-10s", "10-60s", "60-300s", ">300s")
DEPTH_EDGES = (1, 16, 64, 256)
DEPTH_LABELS = ("0", "1-15", "16-63", "64-255", "256+")
NREQ_EDGES = (2, 3, 6, 21, 41, 61)
NREQ_LABELS = ("1", "2", "3-5", "6-20", "21-40", "41-60", "61+")
REGRET_CAP = 200000
LOG_MS = 90000.0  # apparent youth per doubling of the session's requests
NREQ_CAP = 30
BONUS_EDGES = (60000, 180000, 260000)  # ms
BONUS_LABELS = ("<60s", "60-180s", "180-260s", "260s+")
STALE_MS = 1e12  # warm blocks idle longer than this lose their bonus (off)
STALE_BANDS = ("40-60s", "60s+")
BAND_CLS = {"40-60s": "s40", "60s+": "s60"}
CLS_BAND = {"s40": "40-60s", "s60": "60s+"}


def bucket(x, edges, labels):
    for edge, label in zip(edges, labels):
        if x < edge:
            return label
    return labels[-1]


def skey(block):
    s = block.session
    return ("r", block.request) if s is None else s


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}     # insertion-ordered: oldest idle first
        self.idle_cold = {}    # prompt blocks of single-request sessions, never hit
        self.warm_heap = []    # (key, seq, id, stamp), smallest key evicted first
        self.warm_stamp = {}   # id -> stamp of the live heap entry
        self.warm_lru = {}     # insertion-ordered: id -> idle time, oldest first
        self.stale_band = {}   # id -> age band, chosen by the stale cut-off, not yet evicted
        self.seq = 0
        self.sess_req = {}     # session -> last request seen
        self.sess_nreq = {}    # session -> distinct requests seen
        self.sess_last = {}    # session -> last time one of its blocks idled
        self.run_now = None    # current release run: time, last depth, carried k
        self.run_depth = -1
        self.run_k = 0
        self.carry_raised = 0
        # measurements
        self.evicted_output = 0
        self.evicted_prompt = 0
        self.evicted_at = {}   # prompt hash -> (eviction time, class, nreq bucket), oldest first
        self.recomputed = 0
        self.regret_time = dict.fromkeys(TIME_LABELS, 0)
        self.regret_depth = dict.fromkeys(DEPTH_LABELS, 0)
        self.evict_age = dict.fromkeys(TIME_LABELS, 0)
        self.warm_evict_age = dict.fromkeys(TIME_LABELS, 0)
        self.heap_rebuilds = 0
        self.sess_gap = dict.fromkeys(TIME_LABELS, 0)
        self.victims_cold = 0
        self.victims_warm = 0
        self.regret_cold = 0
        self.regret_warm = 0
        self.victims_by_nreq = dict.fromkeys(NREQ_LABELS, 0)
        self.fresh_victims_by_nreq = dict.fromkeys(NREQ_LABELS, 0)
        self.regret_by_nreq = dict.fromkeys(NREQ_LABELS, 0)
        self.hits_by_nreq = dict.fromkeys(NREQ_LABELS, 0)
        self.warm_key_bonus_hist = dict.fromkeys(BONUS_LABELS, 0)
        self.victims_stale = 0
        self.regret_stale = 0
        self.victims_stale_band = dict.fromkeys(STALE_BANDS, 0)
        self.regret_stale_band = dict.fromkeys(STALE_BANDS, 0)
        self.stale_avail = 0   # sum over select calls of stale victims taken
        self.stale_calls = 0   # select calls where the cut-off took at least one
        self.select_calls = 0
        self.cold_sum = 0
        self.sessions = set()
        self.none_session = 0

    def _nb(self, block):
        return bucket(self.sess_nreq.get(skey(block), 0), NREQ_EDGES, NREQ_LABELS)

    def _drop(self, bid):
        self.idle_out.pop(bid, None)
        self.idle_cold.pop(bid, None)
        self.warm_stamp.pop(bid, None)
        self.warm_lru.pop(bid, None)
        self.stale_band.pop(bid, None)

    def on_cached(self, block, now):
        if block.session is None:
            self.none_session += 1
        else:
            self.sessions.add(block.session)
        s = skey(block)
        if self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_nreq[s] = self.sess_nreq.get(s, 0) + 1
            t = self.sess_last.get(s)
            if t is not None:
                self.sess_gap[bucket(now - t, TIME_EDGES, TIME_LABELS)] += 1
        e = self.evicted_at.pop(block.hash, None)
        if e is not None:
            t, cls, nb = e
            self.recomputed += 1
            if cls == "c":
                self.regret_cold += 1
            else:
                band = CLS_BAND.get(cls)
                if band is not None:
                    self.regret_stale += 1
                    self.regret_stale_band[band] += 1
                self.regret_warm += 1
                self.regret_by_nreq[nb] += 1
            self.regret_time[bucket(now - t, TIME_EDGES, TIME_LABELS)] += 1
            self.regret_depth[bucket(block.depth, DEPTH_EDGES, DEPTH_LABELS)] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = skey(block)
        self.sess_last[s] = now
        # blocks idle tail to head: a head shared with another session keeps
        # the bonus of the request that just released its tail
        k = self.sess_nreq.get(s, 0)
        if now == self.run_now and block.depth < self.run_depth and self.run_k > k:
            k = self.run_k
            self.carry_raised += 1
        self.run_now, self.run_depth, self.run_k = now, block.depth, k
        if self.sess_nreq.get(s, 0) <= 1 and block.hits == 0:
            self.idle_cold[block.id] = None
            return
        bonus = LOG_MS * math.log2(min(max(k, 1), NREQ_CAP))
        self.warm_key_bonus_hist[bucket(bonus, BONUS_EDGES, BONUS_LABELS)] += 1
        key = now + bonus
        self.seq += 1
        self.warm_stamp[block.id] = block.stamp
        heapq.heappush(self.warm_heap, (key, self.seq, block.id, block.stamp))
        self.warm_lru.pop(block.id, None)
        self.warm_lru[block.id] = now
        if len(self.warm_heap) > 4 * len(self.warm_stamp) + 50000:
            stamps = self.warm_stamp
            self.warm_heap = [e for e in self.warm_heap if stamps.get(e[2]) == e[3]]
            heapq.heapify(self.warm_heap)
            self.heap_rebuilds += 1

    def on_hit(self, block, now, was_idle):
        self.hits_by_nreq[self._nb(block)] += 1
        self._drop(block.id)

    def on_evicted(self, block, now):
        bid = block.id
        if block.is_output:
            self.evicted_output += 1
        else:
            self.evicted_prompt += 1
            nb = self._nb(block)
            if bid in self.idle_cold:
                cls = "c"
                self.victims_cold += 1
            else:
                band = self.stale_band.get(bid)
                if band is None:
                    cls = "w"
                else:
                    cls = BAND_CLS[band]
                    self.victims_stale_band[band] += 1
                self.victims_warm += 1
                self.victims_by_nreq[nb] += 1
            if block.idle_since is not None:
                ab = bucket(now - block.idle_since, TIME_EDGES, TIME_LABELS)
                self.evict_age[ab] += 1
                if cls != "c":
                    self.warm_evict_age[ab] += 1
                    if now - block.idle_since < 10000:
                        self.fresh_victims_by_nreq[nb] += 1
            ev = self.evicted_at
            ev.pop(block.hash, None)
            ev[block.hash] = (now, cls, nb)
            if len(ev) > REGRET_CAP:
                del ev[next(iter(ev))]
        self._drop(bid)

    def select_victims(self, n, now):
        self.select_calls += 1
        self.cold_sum += len(self.idle_cold)
        victims = list(islice(self.idle_out, n))
        if len(victims) < n:
            victims.extend(islice(self.idle_cold, n - len(victims)))
        lru, stamps = self.warm_lru, self.warm_stamp
        taken = 0
        while len(victims) < n and lru:
            bid, t = next(iter(lru.items()))
            if now - t < STALE_MS:
                break
            del lru[bid]
            stamps.pop(bid, None)  # kills its heap entry
            self.stale_band[bid] = "40-60s" if now - t < 60000 else "60s+"
            victims.append(bid)
            taken += 1
        if taken:
            self.victims_stale += taken
            self.stale_avail += taken
            self.stale_calls += 1
        heap = self.warm_heap
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if stamps.get(bid) == stamp:
                del stamps[bid]  # not chosen twice; on_evicted will find it gone
                lru.pop(bid, None)
                victims.append(bid)
        return victims

    def stats(self):
        nreq_hist = dict.fromkeys(NREQ_LABELS, 0)
        for k in self.sess_nreq.values():
            nreq_hist[bucket(k, NREQ_EDGES, NREQ_LABELS)] += 1
        return {
            "evicted_output": self.evicted_output,
            "evicted_prompt": self.evicted_prompt,
            "recomputed": self.recomputed,
            "regret_time": self.regret_time,
            "regret_depth": self.regret_depth,
            "evict_age": self.evict_age,
            "warm_evict_age": self.warm_evict_age,
            "heap_rebuilds": self.heap_rebuilds,
            "victims_cold": self.victims_cold,
            "victims_warm": self.victims_warm,
            "regret_cold": self.regret_cold,
            "regret_warm": self.regret_warm,
            "victims_by_nreq": self.victims_by_nreq,
            "fresh_victims_by_nreq": self.fresh_victims_by_nreq,
            "regret_by_nreq": self.regret_by_nreq,
            "recomputed_tokens_by_nreq": {
                k: v * self.block_size for k, v in self.regret_by_nreq.items()},
            "hits_by_nreq": self.hits_by_nreq,
            "log_ms": LOG_MS,
            "nreq_cap": NREQ_CAP,
            "warm_key_bonus_hist": self.warm_key_bonus_hist,
            "stale_ms": STALE_MS,
            "victims_stale": self.victims_stale,
            "regret_stale": self.regret_stale,
            "victims_stale_band": self.victims_stale_band,
            "regret_stale_band": self.regret_stale_band,
            "stale_avail": self.stale_avail,
            "stale_calls": self.stale_calls,
            "carry_raised": self.carry_raised,
            "nreq_hist": nreq_hist,
            "cold_frac_at_evict": self.cold_sum / self.select_calls if self.select_calls else 0,
            "sess_gap": self.sess_gap,
            "sessions_seen": len(self.sessions),
            "none_session_blocks": self.none_session,
        }
