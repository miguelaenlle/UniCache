"""Eviction in tiers, each least recently used: generated blocks (never
reused), cold prompt blocks, blocks of multi-turn sessions or already reused
(those of sessions with a queued request last), then shallow shared prefixes.

Admission: shortest expected job first with capped aging. A request's
expected output is the mean generated blocks of finished requests with a
similar prompt length (learned online); its cost is that many decode passes,
weighted up by the cache space it holds meanwhile. Key = arrival + capped
multiple of the cost."""
from bisect import bisect_right
from collections import defaultdict

from kvpolicy.api import Policy as Base

EDGES = [64, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096,
         6144, 8192, 12288, 16384, 24576]
PRIOR_OUT = [600, 600, 650, 650, 400, 400, 320, 320, 110, 110, 120, 120,
             100, 100, 95, 95, 100, 100]  # generated blocks
PRIOR_N = 5
MS_PER_BLOCK = 16 * 21.0
WEIGHT = 5.0
FOLLOW_BONUS_MS = 75000.0 # follow-up turns: their prefix is likely cached
DEEP = 512  # cold blocks this deep are rarely reused: evicted first
MAX_PENALTY_MS = 450000.0
BLOCKS_PER_SLOT = 406.0  # cache blocks per running slot
MEM_NORM = 1.7
CORE_DEPTH = 0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks, never reused
        self.idle = {}      # cold prompt blocks, insertion-ordered: oldest idle first
        self.idle_warm = {} # prompt blocks already reused, or of multi-turn sessions
        self.idle_core = {} # shallow prefix blocks already reused
        self.idle_deep = {} # cold prompt blocks deep in a prompt
        self.sess_reqs = defaultdict(int)
        self.blk_sess = {}  # warm idle block -> session
        self.wait_sess = set()
        self.followup = set()
        self.bucket = {}    # request -> prompt-length bucket
        self.out_blocks = defaultdict(int)
        self.done = set()
        self.sum = [p * PRIOR_N for p in PRIOR_OUT]
        self.cnt = [PRIOR_N] * len(PRIOR_OUT)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            r = block.request
            if r not in self.done:
                self.done.add(r)
                b = self.bucket.get(r)
                o = self.out_blocks.get(r, 0)
                if b is not None:
                    self.sum[b] += o
                    self.cnt[b] += 1
        elif block.depth < CORE_DEPTH and (block.hits > 0 or block.depth < 4):
            self.idle_core[block.id] = None
        elif block.hits == 0 and self.sess_reqs.get(block.session, 0) < 2:
            if block.depth >= DEEP:
                self.idle_deep[block.id] = None
            else:
                self.idle[block.id] = None
        else:
            self.idle_warm[block.id] = None
            self.blk_sess[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_deep.pop(block.id, None)
        if self.idle_warm.pop(block.id, 0) is None:
            del self.blk_sess[block.id]
        self.idle_out.pop(block.id, None)
        self.idle_core.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_deep.pop(block.id, None)
        if self.idle_warm.pop(block.id, 0) is None:
            del self.blk_sess[block.id]
        self.idle_out.pop(block.id, None)
        self.idle_core.pop(block.id, None)

    def select_victims(self, n, now):
        out = []
        for tier in (self.idle_out, self.idle_deep, self.idle):
            for bid in tier:
                if len(out) >= n:
                    return out
                out.append(bid)
        # Blocks of sessions with a request in the queue go last.
        ws, sess, held = self.wait_sess, self.blk_sess, []
        for bid in self.idle_warm:
            if len(out) >= n:
                return out
            if sess.get(bid) in ws:
                held.append(bid)
            else:
                out.append(bid)
        for bid in held:
            if len(out) >= n:
                return out
            out.append(bid)
        for bid in self.idle_core:
            if len(out) >= n:
                break
            out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        bucket = self.bucket
        for w in waiting:
            if w.request not in bucket:
                bucket[w.request] = bisect_right(EDGES, w.prompt_tokens)
                if w.session is not None:
                    self.sess_reqs[w.session] += 1
                    if self.sess_reqs[w.session] > 1:
                        self.followup.add(w.request)
        self.wait_sess = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        s, c = self.sum, self.cnt
        est = [s[b] / c[b] for b in range(len(s))]
        k = WEIGHT * MS_PER_BLOCK / MEM_NORM
        followup = self.followup
        keys = []
        for i, w in enumerate(waiting):
            o = est[bucket[w.request]]
            # decode passes, weighted up by the cache space held meanwhile
            pen = k * o * (1.0 + (w.prompt_tokens / 16 + o / 2) / BLOCKS_PER_SLOT)
            if pen > MAX_PENALTY_MS:
                pen = MAX_PENALTY_MS
            if w.request in followup:
                pen -= FOLLOW_BONUS_MS
            keys.append((w.first_seen + pen, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"est_out_blocks": [round(s / c, 1) for s, c in zip(self.sum, self.cnt)],
                "n": self.cnt, "core_idle": len(self.idle_core),
                "warm_idle": len(self.idle_warm), "cold_idle": len(self.idle)}
