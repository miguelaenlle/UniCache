"""Eviction: generated-token blocks first (never reused); prompt blocks by
idle time plus a bonus for blocks of a session that has had more than one turn.

Admission: shortest predicted output first. A follow-up's output is predicted
as its session's last output; a first turn's as the mean output of finished
first turns with a similar prompt length (0 if none has finished yet)."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

MULTI_BONUS = 30000.0  # ms of extra life for a block of a multi-turn session


def bucket(prompt_tokens):
    return min(prompt_tokens.bit_length(), 13)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # insertion-ordered: oldest idle first
        self.heap = []
        self.idle = {}      # id -> stamp of live heap entry
        self.seq = 0
        self.sess_reqs = defaultdict(set)  # session -> requests seen
        self.req_out = defaultdict(int)    # request -> output blocks so far
        self.req_last = {}                 # request -> deepest prompt block depth
        self.done = set()
        self.sess_last = {}                # session -> output blocks of last finished request
        self.b_sum = defaultdict(float)    # first turns: output blocks per prompt bucket
        self.b_n = defaultdict(int)
        self.first = {}                    # request -> bucket, if predicted as a first turn

    # ---- cache ----
    def on_cached(self, block, now):
        r = block.request
        if block.session is not None:
            self.sess_reqs[block.session].add(r)
        if block.is_output:
            self.req_out[r] += 1
        elif block.depth > self.req_last.get(r, -1):
            self.req_last[r] = block.depth

    def on_idle(self, block, now):
        r = block.request
        if not block.is_output and r not in self.done and block.depth == self.req_last.get(r):
            self.finish(r, block.session)
        if block.is_output:
            self.idle_out[block.id] = None
            return
        key = now
        s = block.session
        if s is not None and len(self.sess_reqs[s]) > 1:
            key += MULTI_BONUS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def finish(self, r, s):
        self.done.add(r)
        out = self.req_out.pop(r, 0)
        b = self.first.pop(r, None)
        if b is not None:  # learn first-turn means from first turns only
            self.b_sum[b] += out
            self.b_n[b] += 1
        if s is not None:
            self.sess_last[s] = out

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            if len(out) >= n:
                return out
            out.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                out.append(bid)
        return out

    # ---- queue ----
    def predict(self, w):
        last = self.sess_last.get(w.session) if w.session is not None else None
        if last is not None:
            self.first.pop(w.request, None)
            return last
        b = bucket(w.prompt_tokens)
        self.first[w.request] = b
        return self.b_sum[b] / self.b_n[b] if self.b_n[b] else 0.0

    def order(self, waiting, running, now):
        if len(waiting) <= 1:
            if waiting:
                self.predict(waiting[0])
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            keys.append((self.predict(w), i))
        keys.sort()
        return [i for _, i in keys]
