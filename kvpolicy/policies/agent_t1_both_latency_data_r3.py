"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by
when they turned idle, with sessions that have already sent a second request
kept longer (they almost always send another), and blocks shared by several
requests kept longer still.

Admission: preempted first, then the request with the least estimated prompt
work left (prompt minus what this session still has cached), aged by waiting
time so long prompts are not starved.
"""
import heapq

from kvpolicy.api import Policy as Base

INF = float("inf")


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, multi_bonus_ms=20000.0,
                 hit_bonus_ms=5000.0, age_tokens_per_s=300.0, out_weight=0.0, **params):
        super().__init__(capacity_blocks, block_size)
        self.multi_bonus = float(multi_bonus_ms)
        self.hit_bonus = float(hit_bonus_ms)
        self.age = float(age_tokens_per_s) / 1000.0
        self.heap = []
        self.idle = {}           # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}      # session -> set of requests seen
        self.chain = {}          # session -> prompt blocks cached by it (max depth + 1)
        self.broken = {}         # session -> lowest evicted prompt depth
        self.n_order = 0
        self.n_reordered = 0
        self.sblocks = {}        # session -> {id: block} prompt blocks it computed, still cached
        self.last_req = {}       # session -> last request seen computing prompt blocks
        self.dead = set()        # ids of blocks on a branch their session has left
        self.n_dead = 0
        self.n_dead_hit = 0
        self.w_out = float(out_weight)
        self.out_req = {}        # session -> request whose output blocks are being counted
        self.out_cur = {}        # session -> output blocks of that request so far
        self.out_avg = {}        # session -> moving average of output blocks per request
        self.out_all = [0.0, 0]  # output blocks, requests (all sessions)
        self.out_err = [0.0, 0]  # |last - avg| before update, to judge the prediction

    def _close_output(self, s):
        """Fold the counted output length of the session's last request into its average."""
        n = self.out_cur.get(s)
        if not n:
            return
        avg = self.out_avg.get(s)
        if avg is None:
            self.out_avg[s] = float(n)
        else:
            self.out_err[0] += abs(n - avg)
            self.out_err[1] += 1
            self.out_avg[s] = 0.5 * avg + 0.5 * n
        self.out_all[0] += n
        self.out_all[1] += 1
        self.out_cur[s] = 0

    def _est_out(self, s):
        avg = self.out_avg.get(s) if s is not None else None
        if s is not None and self.out_cur.get(s):
            cur = float(self.out_cur[s])
            avg = cur if avg is None else 0.5 * avg + 0.5 * cur
        if avg is None:
            t, c = self.out_all
            avg = t / c if c else 8.0
        return avg * self.block_size

    # ---- cache ----
    def _note_request(self, s, r):
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        if len(reqs) < 3:
            reqs.add(r)
        return len(reqs)

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if block.is_output:
            r = block.request
            if r != self.out_req.get(s):
                self._close_output(s)
                self.out_req[s] = r
                self.out_cur[s] = 0
            self.out_cur[s] += 1
            return
        self._note_request(s, block.request)
        r = block.request
        blocks = self.sblocks.get(s)
        if blocks is None:
            blocks = self.sblocks[s] = {}
        if r != self.last_req.get(s):
            # A new request of this session starts computing at this depth: the
            # session's older blocks from here on are a branch it has left.
            self.last_req[s] = r
            d0 = block.depth
            for bid, b in blocks.items():
                if b.depth >= d0 and b.request != r and bid not in self.dead:
                    self.dead.add(bid)
                    self.n_dead += 1
                    stamp = self.idle.get(bid)
                    if stamp is not None:
                        self.seq += 1
                        heapq.heappush(self.heap, (-INF, self.seq, bid, stamp))
        blocks[block.id] = block
        d = block.depth + 1
        if d > self.chain.get(s, 0):
            self.chain[s] = d
        if self.broken.get(s, INF) >= block.depth:
            self.broken.pop(s, None)

    def on_idle(self, block, now):
        if block.is_output or block.id in self.dead:
            key = -INF
        else:
            key = now
            s = block.session
            if s is not None and len(self.sess_reqs.get(s, ())) >= 2:
                key += self.multi_bonus
            if block.hits:
                key += self.hit_bonus
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if block.id in self.dead:
            self.dead.discard(block.id)
            self.n_dead_hit += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.dead.discard(block.id)
        s = block.session
        if s is not None and not block.is_output:
            blocks = self.sblocks.get(s)
            if blocks is not None:
                blocks.pop(block.id, None)
            if block.depth < self.broken.get(s, INF):
                self.broken[s] = block.depth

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
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        keys = []
        for i, w in enumerate(waiting):
            left = w.prompt_tokens - w.computed_tokens
            s = w.session
            if s is not None and not w.preempted:
                reqs = self.sess_reqs.get(s)
                if reqs and w.request not in reqs:
                    cached = bs * min(self.chain.get(s, 0), self.broken.get(s, INF))
                    left -= min(cached, left)
            if self.w_out:
                left += self.w_out * self._est_out(s)
            keys.append((0 if w.preempted else 1, left - self.age * (now - w.first_seen), i))
        out = sorted(range(len(waiting)), key=lambda i: keys[i])
        if out != list(range(len(waiting))):
            self.n_reordered += 1
        return out

    def stats(self):
        return {"sessions": len(self.sess_reqs), "orders": self.n_order,
                "reordered": self.n_reordered,
                "dead_marked": self.n_dead, "dead_hit": self.n_dead_hit,
                "out_blocks_mean": round(self.out_all[0] / max(1, self.out_all[1]), 2),
                "out_blocks_requests": self.out_all[1],
                "out_pred_abs_err_blocks": round(self.out_err[0] / max(1, self.out_err[1]), 2)}
