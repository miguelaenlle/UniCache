"""Joint policy.

Eviction: generated-token blocks first (never reused). Prompt blocks by a key
fixed when they turn idle: the time they turned idle plus HIT_BONUS_MS for each
past reuse (capped), smallest first. So reused prefixes outlive one-off prompts
but still age out. Blocks of sessions with a request waiting are evicted last.

Admission: requests waiting longer than AGE_MS (and preempted ones) first in
arrival order; the rest shortest predicted job first. A job's size is its
predicted output (the session's last output, shrunk toward the global mean)
plus PREFILL_W times its estimated uncached prompt tokens.
"""
import heapq
from collections import OrderedDict, defaultdict

from kvpolicy.api import Policy as Base

AGE_MS = 8000.0
PREFILL_W = 0.0   # output tokens worth one uncached prompt token
SHRINK = 0.8      # weight of the session's last output in the prediction
HIT_BONUS_MS = 20000.0
HIT_CAP = 3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = OrderedDict()
        self.heap = []
        self.idle = {}  # prompt block id -> stamp of its live heap entry
        self.seq = 0
        self.blk_sess = {}
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.sess_last = {}  # session -> [request, output blocks so far]
        self.sess_prev_out = {}  # session -> output blocks of its last turn
        self.out_sum = 0
        self.out_n = 0
        self.waiting_sess = set()
        self.hist = defaultdict(int)
        self.ev_hash = {}
        self.req_cls = {}  # request -> 1 if its session had a past turn when first seen
        self.cls_out = [0, 0]  # output blocks seen so far, per class
        self.cls_n = [0, 0]  # requests seen, per class

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        self.blk_sess[block.id] = s
        if self.ev_hash.pop(block.hash, None) is not None:
            self.hist["recomputed"] += 1
        if block.is_output:
            c = self.req_cls.get(block.request)
            if c is not None:
                self.cls_out[c] += 1
        if s is None:
            return
        if not block.is_output:
            self.sess_blocks[s] += 1
            return
        last = self.sess_last.get(s)
        if last is None or last[0] != block.request:
            if last is not None:
                self.out_sum += last[1]
                self.out_n += 1
            self.sess_last[s] = [block.request, 1]
            self.sess_prev_out[s] = 1
        else:
            last[1] += 1
            self.sess_prev_out[s] = last[1]

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP)
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def _drop(self, bid):
        self.out_idle.pop(bid, None)
        self.idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)
        if not block.is_output:
            self.ev_hash[block.hash] = True
        s = self.blk_sess.pop(block.id, None)
        if s is not None and not block.is_output:
            self.sess_blocks[s] -= 1

    def select_victims(self, n, now):
        v = []
        for bid in self.out_idle:
            if len(v) >= n:
                return v
            v.append(bid)
        heap, idle, ws, bs = self.heap, self.idle, self.waiting_sess, self.blk_sess
        spared = []
        while heap and len(v) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if bs.get(bid) in ws and len(spared) < 4 * n:
                spared.append(e)
                continue
            del idle[bid]
            v.append(bid)
        for e in spared:
            if len(v) < n:
                del idle[e[2]]
                v.append(e[2])
            else:
                heapq.heappush(heap, e)
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        bsz = self.block_size
        co, cn = self.cls_out, self.cls_n
        # mean output (tokens) of first turns and of later turns; in-progress
        # requests bias both down alike, which keeps them comparable
        m0 = (co[0] / cn[0] if cn[0] > 50 else 13.5) * bsz
        m1 = (co[1] / cn[1] if cn[1] > 50 else 16.5) * bsz
        old, rest = [], []
        sb, po, rc = self.sess_blocks, self.sess_prev_out, self.req_cls
        for i, w in enumerate(waiting):
            s = w.session
            p = po.get(s) if s is not None else None
            if w.request not in rc:
                k = 0 if p is None else 1
                rc[w.request] = k
                cn[k] += 1
            if w.preempted or now - w.first_seen > AGE_MS:
                old.append(i)
                continue
            c = sb.get(s, 0) * bsz if s is not None else 0
            out = m0 if p is None else SHRINK * p * bsz + (1 - SHRINK) * m1
            rest.append((out + PREFILL_W * max(w.prompt_tokens - c, 0), i))
        rest.sort()
        return old + [i for _, i in rest]

    def stats(self):
        return {"cls_mean_out_blocks": [o / max(n, 1) for o, n in zip(self.cls_out, self.cls_n)],
                "cls_n": self.cls_n, "idle_prompt": len(self.idle), "hist": dict(self.hist)}
