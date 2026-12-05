"""Eviction: generated-token blocks first (never reused); prompt blocks by
idle time plus a bonus for past reuse (frequency-aware LRU), so shared
prefixes outlive one-off tails. Admission: first come first served."""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, bonus_ms=150000.0, multi_ms=300000.0,
                 **params):
        super().__init__(capacity_blocks, block_size)
        self.bonus_ms = bonus_ms
        self.out = {}   # idle output blocks, oldest first
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.multi_ms = multi_ms
        self.sess_req = {}  # session -> its first request, until a second one shows up
        self.multi = set()  # sessions seen with more than one request
        self.st = {"calls": 0, "waiting_sum": 0, "running_sum": 0, "max_wait_ms": 0.0, "max_prompt": 0}
        self.pre_seen = set()

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and s not in self.multi:
            r = self.sess_req.setdefault(s, block.request)
            if r != block.request:
                self.multi.add(s)
                del self.sess_req[s]

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = now + self.bonus_ms * math.log2(1 + block.hits)
        if block.session in self.multi:
            key += self.multi_ms
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        out = self.out
        while out and len(victims) < n:
            bid = next(iter(out))
            del out[bid]
            victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        st = self.st
        st["calls"] += 1
        st["waiting_sum"] += len(waiting)
        st["running_sum"] += running
        for w in waiting:
            if w.preempted and w.request not in self.pre_seen:
                self.pre_seen.add(w.request)
            st["max_wait_ms"] = max(st["max_wait_ms"], now - w.first_seen)
            if w.prompt_tokens > st["max_prompt"]:
                st["max_prompt"] = w.prompt_tokens
        return list(range(len(waiting)))

    def stats(self):
        d = dict(self.st)
        d["preempted_reqs"] = len(self.pre_seen)
        return d
