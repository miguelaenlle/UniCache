"""Eviction: generated-token blocks first, then never-reused prompt blocks, then
reused ones; least recently idle within each class. Admission: FCFS."""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.hit_events = 0
        self.idle_hits = 0
        self.sess_cached = {}  # session -> prompt blocks it computed still cached
        self.age_rate = params.get("age_rate", 5.0)  # tokens per ms waited
        self.lone_penalty = params.get("lone_penalty", 0.0)
        self.gaps = [0] * 8  # idle-hit gap histogram, powers of 4 seconds
        self.first_hits = 0
        self.multi_hits = 0
        self.hit_bonus = params.get("hit_bonus", 10000.0)  # ms of recency per doubling of hits
        self.sess_bonus = params.get("sess_bonus", 10000.0)  # ms for sessions seen twice
        self.depth_w = params.get("depth_w", 0.0)  # ms of recency lost per block of depth
        self.waiting_sess = set()
        self.out_req = {}  # request -> its prompt-length bucket
        self.out_cnt = [2] * 24  # requests per bucket (with a prior)
        self.out_sum = [40] * 24  # output blocks per bucket (prior: 20 each)
        self.prefill_ms = params.get("prefill_ms", 0.3)  # per uncached prompt token
        self.decode_ms = params.get("decode_ms", 24.0 * 16)  # per output block
        self.age_w = params.get("age_w", 1.0)  # ms of service forgiven per ms waited
        self.sess_reqs = {}  # session -> last request seen
        self.multi = set()  # sessions with more than one request

    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + self.hit_bonus * math.log2(1 + block.hits) - self.depth_w * block.depth
        if block.session in self.multi:
            k += self.sess_bonus
        elif block.hits == 0:
            k -= self.lone_penalty  # unique tail of a session not seen to return
        return k

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            # learn output length by prompt-length bucket (log2 of prompt blocks)
            r = self.out_req.get(block.request)
            if r is None:
                r = self.out_req[block.request] = block.depth.bit_length()
                self.out_cnt[r] += 1
            self.out_sum[r] += 1
        s = block.session
        if s is not None and not block.is_output:
            self.sess_cached[s] = self.sess_cached.get(s, 0) + 1
            last = self.sess_reqs.get(s)
            if last != block.request:
                if last is not None:
                    self.multi.add(s)
                self.sess_reqs[s] = block.request

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = None if block.is_output else block.session
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.hit_events += 1
        self.idle_hits += was_idle
        if block.hits <= 1:
            self.first_hits += 1
        if block.session in self.multi:
            self.multi_hits += 1
        if was_idle and block.idle_since is not None:
            g = (now - block.idle_since) / 1000.0
            b = 0
            while g >= 1 and b < 7:
                g /= 4
                b += 1
            self.gaps[b] += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_cached.get(s, 0) - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                self.sess_cached.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        # blocks of sessions with a request in the queue are kept if possible
        protect, deferred = self.waiting_sess, []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            if idle.get(bid) != stamp:
                continue
            if entry[4] is not None and entry[4] in protect:
                deferred.append(entry)
                continue
            del idle[bid]
            victims.append(bid)
        for entry in deferred:
            if len(victims) < n:
                del idle[entry[2]]
                victims.append(entry[2])
            else:
                heapq.heappush(heap, entry)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        # shortest estimated prefill first, aged so nobody waits too long
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        cached = self.sess_cached
        bs = self.block_size
        pm, dm, aw = self.prefill_ms, self.decode_ms, self.age_w
        osum, ocnt = self.out_sum, self.out_cnt

        def cost(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            c = w.prompt_tokens - bs * cached.get(w.session, 0)
            if c < 0:
                c = 0
            b = min((w.prompt_tokens // bs).bit_length(), 23)
            return pm * c + dm * osum[b] / ocnt[b] - aw * (now - w.first_seen)

        return sorted(range(len(waiting)), key=cost)

    def stats(self):
        out = {str(k): round(self.out_sum[k] / self.out_cnt[k], 1)
               for k in range(24) if self.out_cnt[k] > 2}
        return {"out_by_prompt_log2blocks": out,
                "x": {"hit_events": self.hit_events, "idle_hits": self.idle_hits,
                "first_hits": self.first_hits, "multi_hits": self.multi_hits,
                "gap_hist_4x_s": self.gaps, "multi_sessions": len(self.multi)}}
