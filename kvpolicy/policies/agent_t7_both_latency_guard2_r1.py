"""Output blocks first, then LRU eviction shifted by each session's typical
think time, sparing sessions that have a request waiting; admission by
estimated uncached prompt work, aged by waiting time."""
import heapq

from kvpolicy.api import Policy as Base

FCFS = False
TOK_PER_MS = 1.0# uncached tokens worth one ms of waiting
GAP_WEIGHT = 0.5 # how far a session's expected gap shifts its eviction time
GAP_EWMA = 0.3
GAP_CAP = 60000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.sess_of = {}
        self.seq = 0
        self.depth = {}  # session -> contiguous prompt blocks cached from depth 0
        self.waiting_sessions = set()
        self.seen = set()
        self.last_idle = {}  # session -> last time one of its blocks turned idle
        self.gap = {}        # session -> EWMA of end-to-next-arrival gap, ms
        self.gap_all = 10000.0
        self.spared = 0
        self.prev_prompt = {}
        self.st_total = self.st_bound = self.st_est = self.st_shrink = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output:
            s = block.session
            if self.depth.get(s, 0) == block.depth:
                self.depth[s] = block.depth + 1

    def on_idle(self, block, now):
        self.seq += 1
        s = block.session
        self.idle[block.id] = block.stamp
        self.sess_of[block.id] = s
        if block.is_output:
            key = (0, now)
        else:
            self.last_idle[s] = now
            g = self.gap.get(s, self.gap_all)
            key = (1, now - GAP_WEIGHT * (g - self.gap_all))
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.depth))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.sess_of.pop(block.id, None)
        if not block.is_output:
            s = block.session
            if self.depth.get(s, 0) > block.depth:
                self.depth[s] = block.depth

    def select_victims(self, n, now):
        victims, heap, idle, sess_of = [], self.heap, self.idle, self.sess_of
        prot = self.waiting_sessions
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) == e[3]:
                if sess_of.get(bid) in prot:
                    held.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        self.spared += len(held)
        if len(victims) < n and held:
            held.sort(key=lambda e: e[4])  # take the deepest last-resort blocks
            while held and len(victims) < n:
                e = held.pop()
                del idle[e[2]]
                victims.append(e[2])
        for e in held:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting}
        seen = self.seen
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                s = w.session
                prev = self.prev_prompt.get(s, 0)
                self.st_total += w.prompt_tokens
                self.st_bound += min(prev, w.prompt_tokens)
                self.st_est += min(self.depth.get(s, 0) * self.block_size, w.prompt_tokens)
                if prev > w.prompt_tokens:
                    self.st_shrink += 1
                self.prev_prompt[s] = w.prompt_tokens
                t = self.last_idle.get(w.session)
                if t is not None:
                    g = min(now - t, GAP_CAP)
                    old = self.gap.get(w.session)
                    self.gap[w.session] = g if old is None else old + GAP_EWMA * (g - old)
                    self.gap_all += 0.01 * (g - self.gap_all)
        if FCFS or len(waiting) < 2:
            return list(range(len(waiting)))
        bs, depth = self.block_size, self.depth
        keys = []
        for i, w in enumerate(waiting):
            cached = min(w.prompt_tokens, depth.get(w.session, 0) * bs)
            work = w.prompt_tokens - max(cached, w.computed_tokens)
            pre = 0 if w.preempted else 1
            keys.append((pre, work / TOK_PER_MS - (now - w.first_seen), i))
        keys.sort()
        return [k[2] for k in keys]

    def stats(self):
        t = max(self.st_total, 1)
        return {"spared": self.spared, "gap_all": round(self.gap_all),
                "bound_pct": round(100 * self.st_bound / t, 1),
                "est_pct": round(100 * self.st_est / t, 1),
                "shrink": self.st_shrink}
