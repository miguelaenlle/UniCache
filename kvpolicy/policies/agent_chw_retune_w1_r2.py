"""Joint policy: cost-aware admission with aging, session-aware eviction.

Queue: admit the cheapest waiting request first, where cost is the prompt
tokens it still has to compute (minus what its session has cached), and a
request's cost shrinks the longer it waits, so long prompts are not starved.

Cache: evict generated-token blocks first (never reused), then blocks of
sessions not waiting in the queue, deepest first within LRU order."""
import heapq
from collections import deque

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_S = 0.0  # cost credit per second waited
CAP_FACTOR = 1.42       # wait cap = this x the longest estimated FCFS wait so far
MAX_WAIT_MS = 500000.0     # (reference) past the cap, a request goes ahead of all others
STARVE_MS = 540000.0       # (reference) cap + 40 s: ahead of the overdue too, in arrival order
CACHED_WEIGHT = 0.5     # cached prompt still holds cache space, but costs no compute
DEPTH_MS = 0.0          # extra idle life per block of prefix shallowness
HIT_MS = 30000.0           # extra idle life per past reuse (capped at 8)
OUT, COLD, WAITING = 0, 1, 2


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp of live heap entry
        self.seq = 0
        self.sess_depth = {}    # session -> {block id: depth} of cached prompt blocks
        self.waiting_sess = set()
        self.calls = 0
        # virtual first come first served queue, for the wait cap
        self.prev_waiting = {}
        self.known = set()
        self.fifo = deque()
        self.work_done = 0
        self.fifo_work = 0
        self.fcfs_wait_max = 0.0

    # ---- cache ----
    def _push(self, block, now):
        self.seq += 1
        if block.is_output:
            cls = OUT
        elif block.session in self.waiting_sess or block.hits > 0:
            cls = WAITING
        else:
            cls = COLD
        # shallow blocks are the likeliest to be shared: they live longer
        key = now - DEPTH_MS * block.depth + HIT_MS * min(block.hits, 8)
        heapq.heappush(self.heap, (cls, key, self.seq, block.id, block.stamp, block))

    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_depth.setdefault(block.session, {})[block.id] = block.depth

    def on_idle(self, block, now):
        self.idle[block.id] = block.stamp
        self._push(block, now)

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        d = self.sess_depth.get(block.session)
        if d is not None:
            d.pop(block.id, None)
            if not d:
                del self.sess_depth[block.session]

    def select_victims(self, n, now):
        victims, heap, idle, ws = [], self.heap, self.idle, self.waiting_sess
        while heap and len(victims) < n:
            cls, _, _, bid, stamp, block = heapq.heappop(heap)
            if idle.get(bid) != stamp:
                continue
            if cls == COLD and block.session in ws:
                self._push(block, now)  # its session now waits: keep it longer
                continue
            del idle[bid]
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        self._track_fcfs(waiting, now)
        sd = self.sess_depth
        bs = self.block_size
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        cap = CAP_FACTOR * self.fcfs_wait_max
        starve = cap + STARVE_MS - MAX_WAIT_MS
        keys = []
        for i, w in enumerate(waiting):
            cached = 0
            d = sd.get(w.session)
            if d:
                cached = min(len(d) * bs, w.prompt_tokens)
            cost = w.prompt_tokens - CACHED_WEIGHT * cached - w.computed_tokens
            if w.preempted:
                cost -= 1e9
            waited = now - w.first_seen
            if waited > cap:
                cost -= 1e12  # overdue: ahead of everyone else, cheapest first
                if waited > starve:
                    cost = -2e12 + w.first_seen  # long overdue: arrival order
            keys.append((cost - AGE_TOKENS_PER_S * waited / 1000.0, i))
        keys.sort()
        return [i for _, i in keys]

    def _track_fcfs(self, waiting, now):
        """Estimate how long first come first served would make requests wait:
        replay the prompt tokens actually admitted against arrival order."""
        prev, known, fifo = self.prev_waiting, self.known, self.fifo
        cur = {}
        for w in waiting:
            cur[w.request] = w.prompt_tokens
            if w.request not in known:
                known.add(w.request)
                fifo.append((w.first_seen, w.prompt_tokens))
        for r, t in prev.items():
            if r not in cur:
                self.work_done += t
        self.prev_waiting = cur
        while fifo and self.fifo_work + fifo[0][1] <= self.work_done:
            self.fifo_work += fifo[0][1]
            fifo.popleft()
        if fifo:
            fw = now - fifo[0][0]
            if fw > self.fcfs_wait_max:
                self.fcfs_wait_max = fw

    def stats(self):
        return {"calls": self.calls, "sessions_cached": len(self.sess_depth),
                "fcfs_wait_max_ms": round(self.fcfs_wait_max)}
