"""Joint policy: hit-aware eviction plus shortest-prompt-first admission with aging.

Eviction: generated-token blocks go first (never reused), then prompt blocks
ranked by when they turned idle, with blocks that have been reused before
credited extra time so shared prefixes survive.

Admission: shorter prompts first, but every request gains priority as it waits,
and anything waiting past a hard limit goes first in arrival order, so the
tail of time to first token is protected."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0   # idle-time credit per past reuse of a block
MAX_HIT_CREDIT = 3
MS_PER_TOKEN = 0.25      # admission: 1 prompt token costs this much waiting
URGENT_MS = 6000.0       # waiting longer than this: strict arrival order
SHORT_BLOCKS = 32        # prompts under 512 tokens: evict their blocks early
SHORT_PENALTY_MS = 1e9
LONG_TOKENS = 4096
MAX_LONG_PER_PASS = 1000
MAX_RUNNING_LONG = 1000
LONG_TIMEOUT_MS = 120000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.n_hits = 0
        self.hit_depth = Counter()
        self.evicted_reused = 0
        self.evicted_output = 0
        self.evicted = 0
        self.plen = Counter()
        self.seen = set()
        self.req_depth = {}  # request -> prompt blocks it computed
        self.req_hit = {}
        self.root_use = {}
        self.root_last = {}
        self.gap = Counter()
        self.qlen = Counter()
        self.run_hist = Counter()
        self.pre = set()
        self.out_blocks = {}
        self.req_plen = {}
        self.dt = Counter()
        self.last_order = None
        self.waiting_long = set()
        self.live_long = {}  # long request admitted -> admission time
        self.long_run = Counter()
        self.run_long_hist = Counter()

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] = self.out_blocks.get(block.request, 0) + 1
        else:
            d = self.req_depth.get(block.request, 0)
            if block.depth >= d:
                self.req_depth[block.request] = block.depth + 1
            if block.depth == 0:
                self.root_use[block.hash] = self.root_use.get(block.hash, 0) + 1
                self.root_last[block.hash] = now

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.n_hits += 1
        self.req_hit[block.request] = self.req_hit.get(block.request, 0) + 1
        if block.depth == 0:
            self.root_use[block.hash] = self.root_use.get(block.hash, 0) + 1
            last = self.root_last.get(block.hash)
            if last is not None:
                self.gap[min(int((now - last) // 10000), 30)] += 1
            self.root_last[block.hash] = now
        self.hit_depth[min(block.depth // 64, 8)] += 1

    def on_idle(self, block, now):
        start = self.live_long.pop(block.request, None)  # a long request ended
        if start is not None:
            self.long_run[min(int(now - start) // 5000, 30)] += 1
        if block.is_output:
            key = -1.0
        elif block.hits == 0 and self.req_depth.get(block.request, 0) < SHORT_BLOCKS:
            key = now - SHORT_PENALTY_MS  # short prompts are never shared here
        else:
            key = now + HIT_BONUS_MS * min(block.hits, MAX_HIT_CREDIT)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.evicted += 1
        if block.is_output:
            self.evicted_output += 1
        elif block.hits:
            self.evicted_reused += 1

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
        seen = self.seen
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                self.plen[min(w.prompt_tokens // 512, 16)] += 1
                self.req_plen[w.request] = w.prompt_tokens
        if self.last_order is not None:
            self.dt[min(int((now - self.last_order) // 25), 40)] += 1
        self.last_order = now
        urgent, rest = [], []
        self.qlen[min(len(waiting) // 8, 10)] += 1
        self.run_hist[running // 4] += 1
        for i, w in enumerate(waiting):
            if w.preempted and w.request not in self.pre:
                self.pre.add(w.request)
            age = now - w.first_seen
            if w.preempted or age > URGENT_MS:
                urgent.append((w.first_seen, i))
            else:
                rest.append((MS_PER_TOKEN * (w.prompt_tokens - w.computed_tokens) - age, i))
        urgent.sort()
        rest.sort()
        out = [i for _, i in urgent]
        longs = sum(1 for i in out if waiting[i].prompt_tokens >= LONG_TOKENS)
        # long prompts also generate long outputs: cap how many hold slots
        run_long = self._running_long(waiting, now)
        self.run_long_hist[run_long] += 1
        for _, i in rest:
            if waiting[i].prompt_tokens >= LONG_TOKENS:
                if longs >= MAX_LONG_PER_PASS or run_long + longs >= MAX_RUNNING_LONG:
                    continue  # held
                longs += 1
            out.append(i)
        return out

    def _running_long(self, waiting, now):
        """Long requests that left the queue and have not ended yet."""
        cur = {w.request for w in waiting if w.prompt_tokens >= LONG_TOKENS}
        live = self.live_long
        for r in self.waiting_long - cur:
            live[r] = now  # admitted since the last pass
        self.waiting_long = cur
        for r in [r for r, t in live.items() if now - t > LONG_TIMEOUT_MS]:
            del live[r]
        return len(live)

    def _out_by_plen(self):
        buckets = {}
        for r, p in self.req_plen.items():
            b = 0 if p < 128 else 1 if p < 256 else 2 if p < 512 else 3 if p < 4096 else 4
            buckets.setdefault(b, []).append(self.out_blocks.get(r, 0))
        res = {}
        for b, v in buckets.items():
            v.sort()
            n = len(v)
            res[b] = [n, sum(v) / n] + [v[int(q * (n - 1))] for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]
        noq = [v for r, v in self.out_blocks.items() if r not in self.req_plen]
        res["never_queued"] = [len(noq), sum(noq) / max(1, len(noq))]
        return res

    def stats(self):
        return {
            "hits": self.n_hits,
            "hit_depth_x64": dict(self.hit_depth),
            "evicted": self.evicted,
            "evicted_output": self.evicted_output,
            "evicted_reused": self.evicted_reused,
            "prompt_len_x512": dict(self.plen),
            "root_uses_hist": dict(Counter(min(v, 20) for v in self.root_use.values() if v > 1)),
            "roots_once": sum(1 for v in self.root_use.values() if v == 1),
            "root_gap_x10s": dict(self.gap),
            "qlen_x8": dict(self.qlen),
            "running_x4": dict(self.run_hist),
            "preempted": len(self.pre),
            "order_dt_x25ms": sorted(self.dt.items()),
            "last_now": self.last_order,
            "long_run_x5s": sorted(self.long_run.items()),
            "running_long_hist": sorted(self.run_long_hist.items()),
            "out_by_plen": self._out_by_plen(),
            "long_reqs": sorted(
                (self.req_depth.get(r, 0) + h, h) for r, h in self.req_hit.items() if h > 0
            )[::4],
        }
