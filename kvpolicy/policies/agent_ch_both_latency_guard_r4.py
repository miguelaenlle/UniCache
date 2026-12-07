"""Joint policy.

Eviction: output blocks and never-reused blocks of short prompts go first;
other prompt blocks least recently idle first, with each past hit counting as
if the block turned idle HIT_CREDIT_MS later.

Admission: shortest prompt first with aging. While a long prompt is still
prefilling, other long prompts are held back: the pass's token budget is
shared anyway, and waiting lets them reuse the prefix it is caching."""
import heapq

from kvpolicy.api import Policy as Base

# aging: a request's effective size shrinks by AGE_TOKENS per ms waited
AGE_TOKENS = 2.0
MAX_WAIT_MS = 2500.0
# a never-hit block from a request that computed fewer prompt blocks than this
# is treated like an output block
SHORT_BLOCKS = 128
# reused blocks stay as if they turned idle this much later per hit
HIT_CREDIT_MS = 30000.0
MAX_HITS = 4
# deeper blocks count as idle this much longer per block of depth
DEPTH_MS = 10.0
# prompts at least this long are serialised; a hold lasts at most HOLD_MS
LONG_TOKENS = 1 << 40
HOLD_MS = 2000.0
# prompts this long are not admitted once RESERVE_AT requests run (until MAX_WAIT_MS)
RESERVE_TOKENS = 4096
RESERVE_AT = 14
RESERVE_MAX_WAIT_MS = 4500.0
# at most LONG_CAP such requests run at once (each assumed done after LONG_TTL_MS)
LONG_CAP = 1000
LONG_TTL_MS = 90000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of live heap entry
        self.seq = 0
        self.req_len = {}  # request -> prompt blocks it computed
        self.last_waiting = {}  # request -> prompt tokens, as of the last order call
        self.prefilling = {}  # long request -> (admitted at, last prompt block depth)
        self.n_held = 0
        self.n_done = 0
        self.n_timeout = 0
        self.n_long = 0
        self.n_preempted = 0
        self.out_depth = {}
        self.seen_prompt = {}
        self.last_now = None
        self.dt_hist = [0] * 10
        self.dt_sum = [0.0] * 10
        self.run_hist = [0] * 9
        self.busy_wait = 0
        self.long_running = {}  # long request -> admitted at
        self.long_hist = [0] * 33

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            if block.depth >= self.out_depth.get(r, -1):
                self.out_depth[r] = block.depth
            return
        r = block.request
        if block.depth >= self.req_len.get(r, 0):
            self.req_len[r] = block.depth + 1
        p = self.prefilling.get(r)
        if p is not None and block.depth >= p[1]:
            del self.prefilling[r]
            self.n_done += 1

    def on_idle(self, block, now):
        if self.long_running and block.request in self.long_running:
            del self.long_running[block.request]
        t = now
        if block.is_output:
            tier = 0
        elif block.hits == 0 and self.req_len.get(block.request, 0) < SHORT_BLOCKS:
            tier = 0
        else:
            tier = 1
            t += HIT_CREDIT_MS * min(block.hits, MAX_HITS) - DEPTH_MS * block.depth
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (tier, t, -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[4], e[5]
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        cur = {w.request: w.prompt_tokens for w in waiting}
        self.seen_prompt.update(cur)
        if self.last_now is not None:
            dt = now - self.last_now
            b = 0
            while b < 9 and dt >= 25 * (2 ** b):
                b += 1
            self.dt_hist[b] += 1
            self.dt_sum[b] += dt
            self.run_hist[min(running, 32) // 4] += 1
        self.last_now = now
        if waiting:
            self.busy_wait += 1
        # requests that left the queue since the last pass were admitted
        lr = self.long_running
        for r, pt in self.last_waiting.items():
            if r not in cur and pt >= RESERVE_TOKENS:
                lr[r] = now
            if r not in cur and pt >= LONG_TOKENS:
                self.prefilling[r] = (now, pt // self.block_size - 1)
                self.n_long += 1
        self.last_waiting = cur
        if lr:
            for r in [r for r, t in lr.items() if now - t > LONG_TTL_MS]:
                del lr[r]
        self.long_hist[min(len(lr), 32)] += 1
        long_full = len(lr) >= LONG_CAP
        pf = self.prefilling
        if pf:
            for r in [r for r, p in pf.items() if now - p[0] > HOLD_MS]:
                del pf[r]
                self.n_timeout += 1
        if not waiting:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            rest = w.prompt_tokens - w.computed_tokens
            if rest >= RESERVE_TOKENS and not w.preempted and waited < RESERVE_MAX_WAIT_MS:
                if running >= RESERVE_AT or long_full:
                    self.n_held += 1
                    continue
                k = rest - AGE_TOKENS * waited
            elif w.preempted or waited >= MAX_WAIT_MS:
                if w.preempted:
                    self.n_preempted += 1
                k = -1e12 - waited
            else:
                if pf and rest >= LONG_TOKENS:
                    self.n_held += 1
                    continue
                k = rest - AGE_TOKENS * waited
            keys.append((k, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        edges = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 1 << 40]
        cnt = [0] * len(edges)
        out = [0] * len(edges)
        nout = [0] * len(edges)
        for r, pt in self.seen_prompt.items():
            b = 0
            while pt >= edges[b]:
                b += 1
            cnt[b] += 1
            d = self.out_depth.get(r)
            if d is not None:
                nout[b] += 1
                out[b] += (d + 1) * self.block_size - pt
        return {
            "seen": len(self.seen_prompt),
            "bucket_edges": edges,
            "bucket_count": cnt,
            "bucket_with_out": nout,
            "bucket_mean_out_tokens": [round(o / n, 1) if n else 0 for o, n in zip(out, nout)],
            "long_running_hist": self.long_hist,
            "dt_hist_25ms_x2": self.dt_hist,
            "dt_sum": [round(x) for x in self.dt_sum],
            "running_by4": self.run_hist,
            "calls_with_waiting": self.busy_wait,
            "long_admitted": self.n_long,
            "prefill_done": self.n_done,
            "prefill_timeout": self.n_timeout,
            "held": self.n_held,
            "preempted_seen": self.n_preempted,
        }
