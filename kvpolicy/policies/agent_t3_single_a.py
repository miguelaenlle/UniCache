"""Output blocks first, then LRU. Gathers traffic statistics."""
import heapq
from collections import Counter, defaultdict

from kvpolicy.api import Policy as Base


def bucket(x, edges):
    for e in edges:
        if x < e:
            return "<%s" % e
    return ">=%s" % edges[-1]


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.c = Counter()
        self.reuse_gap = Counter()
        self.hit_depth = Counter()
        self.cached_depth = Counter()
        self.sess_reqs = defaultdict(set)
        self.sess_last = {}
        self.turn_gap = Counter()
        self.req_seen = set()
        self.evict_age = Counter()

    def key(self, block, now):
        return (0 if block.is_output else 1, now)

    def on_cached(self, block, now):
        c = self.c
        c["out_cached" if block.is_output else "prompt_cached"] += 1
        if not block.is_output:
            self.cached_depth[bucket(block.depth, [1, 4, 16, 64, 128])] += 1
        r = block.request
        if r not in self.req_seen:
            self.req_seen.add(r)
            c["requests"] += 1
            s = block.session
            if s is None:
                c["nosession"] += 1
            else:
                if s in self.sess_last:
                    self.turn_gap[bucket((now - self.sess_last[s]) / 1000, [1, 5, 15, 30, 60, 120, 300])] += 1
                self.sess_last[s] = now
                self.sess_reqs[s].add(r)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.c["hits"] += 1
        if block.is_output:
            self.c["out_hits"] += 1
        self.hit_depth[bucket(block.depth, [1, 4, 16, 64, 128])] += 1
        if was_idle and block.idle_since is not None:
            self.reuse_gap[bucket((now - block.idle_since) / 1000, [1, 5, 15, 30, 60, 120, 300])] += 1
        if block.hits == 0:
            self.c["first_hits"] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.c["evict_hits%d" % min(block.hits, 3)] += 1
        if block.idle_since is not None:
            self.evict_age[bucket((now - block.idle_since) / 1000, [1, 5, 15, 30, 60, 120, 300])] += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        turns = Counter(bucket(len(v), [2, 3, 6, 11, 21]) for v in self.sess_reqs.values())
        return {
            "counts": dict(self.c),
            "sessions": len(self.sess_reqs),
            "turns_per_session": dict(turns),
            "turn_gap_s": dict(self.turn_gap),
            "reuse_gap_s": dict(self.reuse_gap),
            "hit_depth": dict(self.hit_depth),
            "cached_depth": dict(self.cached_depth),
            "evict_idle_age_s": dict(self.evict_age),
        }
