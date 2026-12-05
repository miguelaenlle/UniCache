"""Tiered eviction: dead blocks first, then LRU with bonuses for likely reuse.

Order of eviction:
  1. generated-token blocks (a follow-up prompt never contains them)
  2. everything else, oldest idle first (a request's tail before its head),
     with a block's idle time pushed later when
       - its prefix has been requested before, counted across evictions
         (most lost reuse is another session resending an evicted prefix), or
       - its session has already sent more than one request (a multi-turn
         session is far more likely to send another one)
"""
import heapq

from kvpolicy.api import Policy as Base

FREQ_BONUS_MS = 20000.0
FREQ_CAP = 2
SESS_BONUS_MS = 20000.0
GHOST_FACTOR = 4    # remember request counts for this many cache-fulls of hashes


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.freq_bonus = params.get("freq_bonus_ms", FREQ_BONUS_MS)
        self.freq_cap = params.get("freq_cap", FREQ_CAP)
        self.sess_bonus = params.get("sess_bonus_ms", SESS_BONUS_MS)
        self.ghost_max = GHOST_FACTOR * capacity_blocks
        self.outputs = {}   # id -> None, insertion-ordered
        self.heap = []      # (key, seq, id, stamp)
        self.live = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.sess = {}      # session -> [last request seen, requests seen]
        self.freq = {}      # hash -> times requested (cached or hit), oldest first
        self.n_out = self.n_heap = self.n_recached = 0

    def _bump(self, h):
        freq = self.freq
        c = freq.pop(h, 0) + 1
        freq[h] = c     # move to the young end
        if len(freq) > self.ghost_max:
            del freq[next(iter(freq))]
        return c

    def on_cached(self, block, now):
        if block.is_output:
            return
        if self._bump(block.hash) > 1:
            self.n_recached += 1
        s = block.session
        if s is None:
            return
        rec = self.sess.get(s)
        if rec is None:
            self.sess[s] = [block.request, 1]
        elif rec[0] != block.request:
            rec[0] = block.request
            rec[1] += 1

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output:
            self.outputs[bid] = None
            return
        key = now
        c = self.freq.get(block.hash, 1)
        if c > 1:
            key += self.freq_bonus * min(c - 1, self.freq_cap)
        rec = self.sess.get(block.session)
        if rec is not None and rec[1] > 1:
            key += self.sess_bonus
        self.seq += 1
        self.live[bid] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, bid, block.stamp))

    def _forget(self, bid):
        self.outputs.pop(bid, None)
        self.live.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._forget(block.id)
        if not block.is_output:
            self._bump(block.hash)

    def on_evicted(self, block, now):
        self._forget(block.id)

    def select_victims(self, n, now):
        victims = []
        pool = self.outputs
        while pool and len(victims) < n:
            bid = next(iter(pool))
            del pool[bid]
            victims.append(bid)
            self.n_out += 1
        heap, live = self.heap, self.live
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if live.get(bid) == stamp:
                del live[bid]
                victims.append(bid)
                self.n_heap += 1
        return victims

    def stats(self):
        return {
            "evicted_output": self.n_out,
            "evicted_lru": self.n_heap,
            "recached_known_hash": self.n_recached,
            "sessions": len(self.sess),
            "ghost_size": len(self.freq),
        }
