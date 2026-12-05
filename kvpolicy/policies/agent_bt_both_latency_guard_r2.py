"""Joint policy: predicted-shortest-job-first admission with aging, and eviction
that drops generated-token blocks first, then prompt blocks least recently
used, with shared and multi-turn-session blocks kept longer.

The server is decode bound: a request holds one of the 32 slots (and its share
of the cache) for as many passes as it generates tokens. In this traffic short
prompts generate far more than long ones, and follow-up turns generate little,
so the expected generated length is learned online per (prompt length bucket,
first turn or not) from requests that finished. Waiting requests are ranked by
(wait + WAIT0) / expected length^BETA, so short jobs go first but every job's
priority grows while it waits; a request waiting over GUARD_MS goes first."""
import heapq
from bisect import bisect_right
from math import log
from collections import defaultdict

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 60_000.0       # each past reuse makes a block look this much fresher
SESSION_BONUS_MS = 120_000.0  # prompt blocks of a multi-turn session

EDGES = [256, 512, 1024, 2048, 3072, 4096, 6144, 8192, 16384]
# prior mean generated blocks per bucket (first turn), from an earlier replay
PRIOR_FIRST = [680, 460, 350, 120, 165, 120, 130, 85, 95, 117]
PRIOR_LATER = 65
PRIOR_WEIGHT = 10
WAIT0_MS = 30_000.0
BETA = 3.0
TAU_MS = 150_000.0  # priority grows e-fold every TAU_MS of waiting, on top of the ratio
GUARD_MS = 1_000_000.0
FREE_SHARE = 0.99    # share of the cache counted as usable when checking fit
NO_SKIP_MS = 600_000.0  # a request waiting longer is never jumped over


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> live prompt blocks
        self.sess_turns = defaultdict(set)   # session -> requests seen
        self.out_blocks = defaultdict(int)   # request -> generated blocks so far
        self.req_class = {}                  # request -> class index
        self.done = set()
        n = len(EDGES) + 1
        # classes 0..n-1: first turn by bucket; n..2n-1: later turns by bucket
        self.cls_sum = [p * PRIOR_WEIGHT for p in PRIOR_FIRST] + [PRIOR_LATER * PRIOR_WEIGHT] * n
        self.cls_n = [PRIOR_WEIGHT] * (2 * n)
        self.n_order = 0
        self.n_skip = 0
        self.held_blocks = 0  # blocks held by running requests

    # ---- cache ----
    def on_cached(self, block, now):
        self.held_blocks += 1
        if block.is_output:
            self.out_blocks[block.request] += 1
        elif block.session is not None:
            self.sess_blocks[block.session] += 1
            self.sess_turns[block.session].add(block.request)

    def on_idle(self, block, now):
        self.held_blocks -= 1
        r = block.request
        if r not in self.done:
            # first block of a request to turn idle: it ended (or, rarely, was preempted)
            self.done.add(r)
            c = self.req_class.pop(r, None)
            if c is not None:
                self.cls_sum[c] += self.out_blocks.get(r, 0)
                self.cls_n[c] += 1
            self.out_blocks.pop(r, None)
        if block.is_output:
            key = -1e18 + now
        else:
            key = now + HIT_BONUS_MS * min(block.hits, 8)
            if block.session is not None and len(self.sess_turns.get(block.session, ())) > 1:
                key += SESSION_BONUS_MS
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.held_blocks += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.session is not None and not block.is_output:
            s = block.session
            c = self.sess_blocks.get(s, 0) - 1
            if c <= 0:
                self.sess_blocks.pop(s, None)
            else:
                self.sess_blocks[s] = c

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        req_class, cls_sum, cls_n = self.req_class, self.cls_sum, self.cls_n
        nb = len(EDGES) + 1
        keyed = []
        for i, w in enumerate(waiting):
            c = req_class.get(w.request)
            if c is None:
                later = w.session is not None and len(self.sess_turns.get(w.session, ())) > 0
                c = bisect_right(EDGES, w.prompt_tokens) + (nb if later else 0)
                req_class[w.request] = c
            wait = now - w.first_seen
            if w.preempted or wait > GUARD_MS:
                keyed.append((-1e30 - wait, i))
                continue
            est = cls_sum[c] / cls_n[c]
            keyed.append((BETA * log(est) - log(wait + WAIT0_MS) - wait / TAU_MS, i))
        keyed.sort()
        if len(keyed) <= 1:
            return [i for _, i in keyed]
        # The engine stops at the first request that does not fit. Move requests
        # whose prompt does not fit in the free blocks behind those that do, but
        # never past one that has waited longer than NO_SKIP_MS.
        free = self.capacity_blocks * FREE_SHARE - self.held_blocks
        bs = self.block_size
        front, back = [], []
        for k, (_, i) in enumerate(keyed):
            w = waiting[i]
            need = (w.prompt_tokens - w.computed_tokens) // bs + 1
            if need <= free:
                free -= need
                front.append(i)
            elif now - w.first_seen > NO_SKIP_MS or w.preempted:
                back.append(i)
                back.extend(j for _, j in keyed[k + 1:])
                break
            else:
                back.append(i)
        if back and front and back[0] != keyed[len(front)][1]:
            self.n_skip += 1
        return front + back

    def stats(self):
        return {"order_calls": self.n_order, "skip_passes": self.n_skip,
                "held_blocks_end": self.held_blocks,
                "est_out_blocks": [round(s / n, 1) for s, n in zip(self.cls_sum, self.cls_n)],
                "finished_by_class": [n - PRIOR_WEIGHT for n in self.cls_n]}
