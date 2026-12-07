"""Joint policy: eviction protects sessions likely to come back (and those
waiting right now); admission is shortest-uncached-prompt first with aging so
the tail does not grow."""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 1.0 # aging: 1 s of waiting is worth 1000 prompt tokens
HARD_WAIT_MS = 30000.0    # anyone waiting this long goes first, in arrival order
PROTECT_HITS = 1 << 30
HARD_BY_WORK = False
YOUNG_MS = 6000.0         # idle blocks younger than this are likely about to be reused
HOLD_MS = 8000.0        # hold a request back at most this long to spare them         # blocks reused this often are evicted last
USE_COLD = False
MEM_WEIGHT = 0.25       # a running request holds its whole prompt in KV
COLD_AFTER_MS = 5000.0    # single-request sessions' blocks go first once idle this long
USE_SJF = True


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}    # idle generated-token blocks, oldest first
        self.cold_idle = {}   # idle prompt blocks unlikely to be reused
        self.hot_idle = {}    # idle prompt blocks of returning sessions / shared
        self.blocks = {}      # id -> Block for cached prompt blocks
        self.sess_blocks = defaultdict(int)   # session -> cached prompt blocks
        self.sess_reqs = defaultdict(set)     # session -> requests seen
        self.waiting_sessions = set()
        self.n_order = 0
        self.n_reordered = 0
        self.n_hard = 0
        self.n_held = 0
        self.live = 0   # blocks in the cache (held or idle)
        self.gap_hist = defaultdict(int)
        self.hit_nreq = defaultdict(int)
        self.hit_depth = defaultdict(int)
        self.hit_hits = defaultdict(int)
        self.ev_age = defaultdict(int)
        self.preempt_seen = set()
        self.max_running = 0
        self.run_hist = defaultdict(int)

    # ---- cache ----
    def _hot(self, b):
        if not USE_COLD:
            return True
        return b.hits > 0 or b.session is None or len(self.sess_reqs[b.session]) > 1

    def on_cached(self, block, now):
        self.live += 1
        if block.is_output:
            return
        self.blocks[block.id] = block
        if block.session is not None:
            self.sess_blocks[block.session] += 1
            self.sess_reqs[block.session].add(block.request)

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        elif self._hot(block):
            self.hot_idle[block.id] = now
        else:
            self.cold_idle[block.id] = now

    def _drop(self, bid):
        self.out_idle.pop(bid, None)
        self.cold_idle.pop(bid, None)
        self.hot_idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)
        if was_idle and not block.is_output and block.idle_since is not None:
            g = now - block.idle_since
            k = "lt1s" if g < 1e3 else "lt10s" if g < 1e4 else "lt60s" if g < 6e4 else "lt300s" if g < 3e5 else "ge300s"
            self.gap_hist[k] += 1
            self.hit_nreq[min(len(self.sess_reqs[block.session]), 3)] += 1
            self.hit_depth[min(block.depth // 64, 8)] += 1
            self.hit_hits[min(block.hits, 3)] += 1

    def on_evicted(self, block, now):
        self.live -= 1
        self._drop(block.id)
        if not block.is_output and block.idle_since is not None:
            g = now - block.idle_since
            k = "lt1s" if g < 1e3 else "lt10s" if g < 1e4 else "lt60s" if g < 6e4 else "lt300s" if g < 3e5 else "ge300s"
            self.ev_age[k] += 1
        b = self.blocks.pop(block.id, None)
        if b is not None and b.session is not None:
            self.sess_blocks[b.session] -= 1

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        cutoff = now - COLD_AFTER_MS
        late_cold = []
        for bid, t in self.cold_idle.items():
            if len(victims) >= n:
                return victims
            if t <= cutoff:
                victims.append(bid)
            else:
                late_cold.append(bid)
                break  # insertion order is idle order: the rest are younger
        if len(victims) >= n:
            return victims
        ws = self.waiting_sessions
        skipped = []
        blocks = self.blocks
        for bid in self.hot_idle:
            if len(victims) >= n:
                return victims
            b = blocks.get(bid)
            if b is not None and (b.session in ws or b.hits >= PROTECT_HITS):
                skipped.append(bid)
            else:
                victims.append(bid)
        chosen = set(victims)
        for bid in self.cold_idle:
            if len(victims) >= n:
                return victims
            if bid not in chosen:
                victims.append(bid)
        for bid in skipped:
            if len(victims) >= n:
                break
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        for w in waiting:
            if w.preempted and w.request not in self.preempt_seen:
                self.preempt_seen.add(w.request)
        self.max_running = max(self.max_running, running)
        self.run_hist[running // 4] += 1
        if not waiting:
            return []
        bs = self.block_size
        hard, rest = [], []
        need = {}
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            cached = self.sess_blocks.get(w.session, 0) * bs if w.session is not None else 0
            uncached = max(w.prompt_tokens - cached, 0)
            need[i] = uncached // bs + 1
            work = uncached + MEM_WEIGHT * w.prompt_tokens
            if age >= HARD_WAIT_MS:
                hard.append((work if HARD_BY_WORK else w.first_seen, i))
                continue
            rest.append((work - AGE_TOKENS_PER_MS * age, i))
        hard.sort()
        rest.sort()
        out = [i for _, i in hard]
        if YOUNG_MS > 0 and rest:
            # Room that costs nothing: free blocks, output blocks, and prompt
            # blocks idle long enough that their session is unlikely to be back.
            avail = self.capacity_blocks - self.live + len(self.out_idle)
            total = sum(need[i] for _, i in hard) + sum(need[i] for _, i in rest)
            cutoff = now - YOUNG_MS
            for t in self.hot_idle.values():
                if t > cutoff or avail >= total:
                    break
                avail += 1
            for _, i in hard:
                avail -= need[i]
            for _, i in rest:
                if need[i] <= avail or now - waiting[i].first_seen >= HOLD_MS:
                    out.append(i)
                    avail -= need[i]
                else:
                    self.n_held += 1
        else:
            out += [i for _, i in rest]
        if hard:
            self.n_hard += 1
        if out != list(range(len(waiting))):
            self.n_reordered += 1
        return out

    def stats(self):
        multi = sum(1 for s in self.sess_reqs.values() if len(s) > 1)
        return {"preempted": len(self.preempt_seen), "max_running": self.max_running,
                "running_by4": dict(self.run_hist),
                "orders": self.n_order, "reordered": self.n_reordered,
                "hard": self.n_hard, "held": self.n_held, "sessions": len(self.sess_reqs),
                "multi_sessions": multi, "gap": dict(self.gap_hist),
                "hit_nreq": dict(self.hit_nreq), "hit_depth64": dict(self.hit_depth),
                "hit_prev_hits": dict(self.hit_hits), "evict_idle_age": dict(self.ev_age)}
