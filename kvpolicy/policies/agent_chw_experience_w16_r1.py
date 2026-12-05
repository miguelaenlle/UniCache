"""Joint policy: session-aware eviction + cheapest-first admission with an age cutoff.

Eviction: generated-token blocks first (never reused), then prompt blocks of
sessions with no request waiting, then those of sessions with a request
waiting; least recently idle first within each class.

Admission: the server is overloaded, so mean latency is dominated by queueing.
Requests are ordered by estimated prefill work (prompt tokens minus what the
session has cached), except that requests waiting longer than AGE_MS go first
in arrival order, which bounds the tail.
"""
import heapq
import math
from collections import deque

from kvpolicy.api import Policy as Base

AGE_MS = 1_320_000.0
OUT_W = 0.0 # weight of a predicted decode token against an uncached prompt token
WAIT_W = 1.0# cost tokens credited per ms waited: smooth aging that bounds the tail
PRIOR_OUT = 60.0 # output blocks assumed before any are measured
RATE_WINDOW_MS = 120_000.0
USE_SESSION = True
SESSION_CLASSES = False
HIT_CLASS = False
DEPTH_W = 0.0 # ms of idle age one block of depth is worth: deep blocks go first
HIT_W = 200000.0
HALF_MS = 1_800_000.0  # half-life of a prefix's hit count
SESS_W = 0.0 # ms of idle age a block is worth if its session has sent 2+ requests
RUN_PRED = False  # running requests reserve their predicted remaining output blocks
RUN_MIN = 16  # least headroom kept per running request under RUN_PRED
RESERVE = 20# blocks of decode headroom kept per running request when admitting
RESERVE_F = 0.5# newcomer's decode headroom, in units of its predicted output blocks
NEED_F = 0.8 # share of a waiting prompt's blocks assumed to need new space  # ms of idle age one past hit is worth
HOLD_RUNNING = 99 # with this many running, hold back prompts of HOLD_TOK+ tokens
HOLD_TOK = 4096
HOLD_MS = 2000.0  # a held-back prompt is released once it has waited this long
REMISS = True  # a prefix recomputed after eviction counts as one more hit
HASH_HITS = True  # rank by a prefix's hits across evictions, not the current block's
SHORT_TOK = 0# prompt blocks of shorter prompts are never reused here: evict with output blocks


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}      # idle output blocks, insertion-ordered
        self.cold = {}     # idle prompt blocks of sessions with nothing waiting: id -> stamp
        self.hhits = {}    # prefix hash -> hits over all its lifetimes in the cache
        self.hseen = {}    # prefix hashes ever cached
        self.cheap = []    # heap over cold: (key, seq, id, stamp), smallest evicted first
        self.seq = 0
        self.rcold = {}    # request -> {id: depth} of its idle cold prompt blocks
        self.cut = {}      # request -> shallowest evicted prompt depth
        self.n_dead = 0
        self.run = {}      # admitted, not yet ended: request -> predicted output blocks
        self.prev_wait = {}  # request -> predicted output blocks, as of the last pass
        self.run_hist = [0] * 33
        self.wait_passes = 0
        self.n_pre = 0
        self.live = 0      # blocks in the cache (cached, not yet evicted)
        self.n_gated = 0
        self.shared = {}   # same, but reused at least once
        self.hot = {}      # idle prompt blocks of sessions with a request waiting
        self.where = {}    # id -> dict it lives in
        self.sess_of = {}  # id -> session
        self.cached = {}   # session -> cached prompt blocks
        self.waiting_sessions = set()
        self.n_aged = 0
        self.max_queue = 0
        self.outn = {}     # request -> output blocks (stats)
        self.plen = {}     # request -> prompt tokens (stats)
        self.sess_n = {}   # session -> requests seen
        self.rinfo = {}    # request -> (prompt-size bucket, session)
        self.bsum = [0] * 18  # output blocks per prompt-size bucket
        self.bcnt = [0] * 18  # requests with output per bucket
        self.ssum = {}     # session -> output blocks
        self.scnt = {}     # session -> requests with output
        self.samples = deque()  # (now, requests admitted so far)
        self.dmax = 0.0
        self.arrival_d = []     # drain time seen by each new arrival (stats)

    # ---- cache ----
    def on_cached(self, block, now):
        self.live += 1
        if REMISS and not block.is_output and block.hash in self.hseen:
            # recomputed after an eviction: a missed reuse counts as a hit
            self.hbump(block.hash, now)
        self.hseen[block.hash] = None
        if block.is_output:
            r = block.request
            first = r not in self.outn
            self.outn[r] = self.outn.get(r, 0) + 1
            info = self.rinfo.get(r)
            if info is not None:
                k, s = info
                self.bsum[k] += 1
                if first:
                    self.bcnt[k] += 1
                if s is not None:
                    self.ssum[s] = self.ssum.get(s, 0) + 1
                    if first:
                        self.scnt[s] = self.scnt.get(s, 0) + 1
        if not block.is_output and block.session is not None:
            self.cached[block.session] = self.cached.get(block.session, 0) + 1
            self.sess_of[block.id] = block.session

    def on_idle(self, block, now):
        self.run.pop(block.request, None)  # its blocks turn idle when it ends
        if block.is_output or self.plen.get(block.request, 1 << 30) < SHORT_TOK:
            d = self.out
        elif SESSION_CLASSES and block.session in self.waiting_sessions:
            d = self.hot
        elif HIT_CLASS and block.hits > 0:
            d = self.shared
        elif block.depth > self.cut.get(block.request, 1 << 30):
            d = self.out  # its prefix is gone: it can never be reused
        else:
            d = self.cold
            self.rcold.setdefault(block.request, {})[block.id] = block.depth
            self.seq += 1
            multi = SESS_W if self.sess_n.get(block.session, 0) > 1 else 0.0
            h = self.hget(block.hash, now) if HASH_HITS else block.hits
            h = math.log2(1 + h)
            heapq.heappush(self.cheap, (now - DEPTH_W * block.depth + HIT_W * h + multi,
                                        self.seq, block.id, block.stamp))
        d[block.id] = block.stamp
        self.where[block.id] = d

    def hget(self, h, now):
        e = self.hhits.get(h)
        if e is None:
            return 0.0
        return e[0] * 0.5 ** ((now - e[1]) / HALF_MS)

    def hbump(self, h, now):
        self.hhits[h] = (self.hget(h, now) + 1.0, now)

    def on_hit(self, block, now, was_idle):
        self.hbump(block.hash, now)
        d = self.where.pop(block.id, None)
        if d is not None:
            d.pop(block.id, None)
        rc = self.rcold.get(block.request)
        if rc is not None:
            rc.pop(block.id, None)

    def on_evicted(self, block, now):
        self.live -= 1
        d = self.where.pop(block.id, None)
        if d is not None:
            d.pop(block.id, None)
        r = block.request
        rc = self.rcold.get(r)
        if rc is not None:
            rc.pop(block.id, None)
        if not block.is_output and block.depth < self.cut.get(r, 1 << 30):
            self.cut[r] = dep = block.depth
            if rc:
                cold, out, where = self.cold, self.out, self.where
                for bid in [b for b, x in rc.items() if x > dep]:
                    del rc[bid]
                    st = cold.pop(bid, None)
                    if st is not None:
                        out[bid] = st
                        where[bid] = out
                        self.n_dead += 1
        s = self.sess_of.pop(block.id, None)
        if s is not None:
            c = self.cached.get(s, 0) - 1
            if c > 0:
                self.cached[s] = c
            else:
                self.cached.pop(s, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, cold, where = self.cheap, self.cold, self.where
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if cold.get(bid) == stamp:
                del cold[bid]
                where.pop(bid, None)
                victims.append(bid)
        for d in (self.shared, self.hot):
            for bid in d:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) > self.max_queue:
            self.max_queue = len(waiting)
        rh = self.run_hist
        rh[min(running, 32)] += 1
        if waiting:
            self.wait_passes += 1
            self.n_pre += sum(1 for w in waiting if w.preempted)
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        cached, bs = self.cached, self.block_size
        aged, rest, pred = [], [], {}
        plen, rinfo, bsum, bcnt, ssum, scnt = self.plen, self.rinfo, self.bsum, self.bcnt, self.ssum, self.scnt
        # drain time: queue length / recent admission rate (a FCFS newcomer's wait)
        admitted = len(plen) - len(waiting)
        samples = self.samples
        if not samples or now - samples[-1][0] >= 5_000.0:
            samples.append((now, admitted))
            while len(samples) > 2 and now - samples[0][0] > RATE_WINDOW_MS:
                samples.popleft()
        drain = None
        t0, a0 = samples[0]
        if now - t0 > 30_000.0 and admitted > a0:
            drain = len(waiting) * (now - t0) / (admitted - a0)
            if drain > self.dmax:
                self.dmax = drain
        for i, w in enumerate(waiting):
            p = w.prompt_tokens
            k = min(p.bit_length(), 17)
            if w.request not in plen:
                plen[w.request] = p
                if w.session is not None:
                    self.sess_n[w.session] = self.sess_n.get(w.session, 0) + 1
                rinfo[w.request] = (k, w.session)
                if drain is not None:
                    self.arrival_d.append(drain)
            # predicted output blocks: the session's history, else the prompt-size bucket's
            n = scnt.get(w.session, 0)
            if n and USE_SESSION:
                o = ssum[w.session] / n
            elif bcnt[k] >= 5:
                o = bsum[k] / bcnt[k]
            else:
                o = PRIOR_OUT
            pred[i] = o
            # prefill tokens not cached, plus predicted decode tokens
            eff = p - cached.get(w.session, 0) * bs if w.session is not None else p
            cost = max(eff, 0) + OUT_W * bs * o - WAIT_W * (now - w.first_seen)
            if now - w.first_seen > AGE_MS:
                aged.append((w.first_seen, i))
            else:
                rest.append((cost, i))
        if aged:
            self.n_aged += 1
            aged.sort()
        rest.sort()
        if running >= HOLD_RUNNING:
            rest = [(c, i) for c, i in rest if waiting[i].prompt_tokens < HOLD_TOK
                    or now - waiting[i].first_seen > HOLD_MS]
        out = [i for _, i in aged] + [i for _, i in rest]
        if RESERVE > 0 and running > 0:
            # admit only while the blocks held by running requests, plus decode headroom,
            # leave room for the newcomer's prompt: avoids preempting running requests
            idle = len(self.out) + len(self.cold) + len(self.shared) + len(self.hot)
            if RUN_PRED:
                outn = self.outn
                held_back = sum(max(RUN_MIN, o - outn.get(r, 0)) for r, o in self.run.items())
                held_back += RESERVE * max(running - len(self.run), 0)
            else:
                held_back = RESERVE * running
            budget = self.capacity_blocks - (self.live - idle) - held_back
            kept = []
            for i in out:
                need = NEED_F * waiting[i].prompt_tokens / bs + RESERVE_F * pred[i]
                if need > budget:
                    self.n_gated += 1
                    break
                budget -= need
                kept.append(i)
            out = kept
        # requests that left the queue since the last pass were admitted
        cur = {waiting[i].request: o for i, o in pred.items()}
        run = self.run
        for r, o in self.prev_wait.items():
            if r not in cur:
                run[r] = o
        for r in cur:
            run.pop(r, None)
        self.prev_wait = cur
        return out

    def stats(self):
        b = {}
        for r, p in self.plen.items():
            k = "<512" if p < 512 else "<2k" if p < 2048 else "<4k" if p < 4096 else "<8k" if p < 8192 else "8k+"
            o = self.outn.get(r, 0)
            e = b.setdefault(k, [0, 0, 0, 0])
            e[0] += 1
            e[1] += o
            e[2] += o * o
            e[3] += p
        b = {k: {"n": n, "mean_out_blocks": s / n, "sd": max(q / n - (s / n) ** 2, 0) ** 0.5, "mean_prompt": t / n}
             for k, (n, s, q, t) in b.items()}
        ad = sorted(self.arrival_d)
        q = {str(x): ad[min(int(x / 100 * len(ad)), len(ad) - 1)] for x in (50, 90, 95, 99)} if ad else {}
        return {"max_queue": self.max_queue, "passes_with_aged": self.n_aged, "out_by_prompt": b,
                "drain_max": self.dmax, "arrival_drain_q": q, "arrivals_measured": len(ad),
                "run_hist": self.run_hist, "wait_passes": self.wait_passes, "preempted_waiting": self.n_pre,
                "gated": self.n_gated, "dead_moved": self.n_dead, "live": self.live}
