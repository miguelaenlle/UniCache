"""Joint policy.

Eviction: weighted LRU. Output blocks go first (never reused); prompt blocks are
ranked by when they turned idle plus a bonus for likely reuse (already shared,
or from a session with >= 2 turns). Blocks of sessions with a request waiting
in the queue are evicted only as a last resort.

Admission: shortest predicted job first, with aging. The predicted output
length of a request is learned online: from its session's previous turn when
there is one (consecutive turns correlate), otherwise from past first turns
with a similar prompt length. Anyone waiting longer than AGE_CAP_MS goes first,
in arrival order, to protect the tail."""
import heapq
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base

SHARED_BONUS = 60000.0    # ms: block already reused by another request
MULTI_BONUS = 30000.0     # ms: block of a session that has had >= 2 turns
MS_PER_OUT_BLOCK = 1500.0  # admission: ms of queue priority per predicted output block
AGE_CAP_MS = 13500.0      # admission: past this wait, go first in arrival order
TURN_W = 0.55             # weight of the previous turn's output in the prediction
PRIOR_N = 20.0            # shrinkage of per-bucket means toward the global mean
BUCKETS_PER_OCTAVE = 6    # prompt-length buckets for first-turn predictions


def _bucket(tokens):
    return int(math.log2(tokens + 1) * BUCKETS_PER_OCTAVE)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live entry
        self.seq = 0
        self.sess_reqs = defaultdict(set)    # session -> requests that cached blocks
        self.sess_blocks = defaultdict(int)  # session -> its prompt blocks in cache
        self.block_sess = {}
        self.waiting_sess = set()
        self.sess_last = {}                  # session -> latest request
        self.out_n = defaultdict(int)        # request -> output blocks generated
        self.ptoks = {}                      # request -> prompt tokens
        self.first_turn = set()              # requests that opened their session
        self.done = set()
        # learned output length (blocks): first turns by prompt bucket, later turns
        self.b_sum = defaultdict(float)
        self.b_cnt = defaultdict(int)
        self.t1_sum, self.t1_cnt = 13.7 * PRIOR_N, PRIOR_N
        self.tn_sum, self.tn_cnt = 19.0 * PRIOR_N, PRIOR_N

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        r = block.request
        reqs = self.sess_reqs[s]
        if r not in reqs:
            if not reqs:
                self.first_turn.add(r)
            reqs.add(r)
            self.sess_last[s] = r
        if block.is_output:
            self.out_n[r] += 1
        else:
            self.sess_blocks[s] += 1
            self.block_sess[block.id] = s

    def _finish(self, r):
        self.done.add(r)
        o = self.out_n[r]
        if r in self.first_turn:
            p = self.ptoks.get(r)
            if p is not None:
                b = _bucket(p)
                self.b_sum[b] += o
                self.b_cnt[b] += 1
            self.t1_sum += o
            self.t1_cnt += 1
        else:
            self.tn_sum += o
            self.tn_cnt += 1

    def on_idle(self, block, now):
        if block.is_output:
            key = -1e18 + now
            if block.request not in self.done:
                self._finish(block.request)
        else:
            key = now - block.depth * 1e-3
            if block.hits > 0:
                key += SHARED_BONUS
            s = block.session
            if s is not None and len(self.sess_reqs[s]) >= 2:
                key += MULTI_BONUS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.block_sess.pop(block.id, None)
        if s is not None:
            self.sess_blocks[s] -= 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        waiting, block_sess = self.waiting_sess, self.block_sess
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) != stamp:
                continue
            if waiting and block_sess.get(bid) in waiting:
                held.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        for e in held:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def predict(self, w):
        s = w.session
        prev = self.sess_last.get(s) if s is not None else None
        if prev is not None and prev != w.request:
            return TURN_W * self.out_n[prev] + (1 - TURN_W) * (self.tn_sum / self.tn_cnt)
        g = self.t1_sum / self.t1_cnt
        b = _bucket(w.prompt_tokens)
        return (self.b_sum[b] + PRIOR_N * g) / (self.b_cnt[b] + PRIOR_N)

    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        ptoks = self.ptoks
        for w in waiting:
            if w.request not in ptoks:
                ptoks[w.request] = w.prompt_tokens
        if len(waiting) < 2:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            if now - w.first_seen > AGE_CAP_MS:
                keys.append((w.first_seen - 1e12, i))
            else:
                keys.append((w.first_seen + MS_PER_OUT_BLOCK * self.predict(w), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        g = self.t1_sum / self.t1_cnt
        return {"t1_mean": round(g, 2), "tn_mean": round(self.tn_sum / self.tn_cnt, 2),
                "bucket_means": {b: [self.b_cnt[b], round(self.b_sum[b] / self.b_cnt[b], 1)]
                                 for b in sorted(self.b_cnt)}}
