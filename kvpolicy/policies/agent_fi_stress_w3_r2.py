"""Joint policy: output-first LRU eviction that favours long-running sessions;
shortest-uncached-work-first admission with aging."""
import heapq
import math

from kvpolicy.api import Policy as Base

TURN_BONUS_MS = -3000.0# idle blocks of a session kept this much longer per log2(turns)
WORK_PER_MS = 0.2       # tokens of work forgiven per ms waited (aging)
TURN_SCHED = 0.0
STARVE_MS = 1e12     # waiting longer than this jumps the queue      # tokens of work forgiven per turn the session has had
FCFS = False
DEC_W = 1.0             # prompt-token equivalents per expected output token
PROTECT_WAITING = False  # skip queued sessions' blocks in eviction (hurt: sub 16)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp
        self.seq = 0
        self.sess_depths = {}    # session -> {depth: cached prompt blocks at that depth}
        self.sess_contig = {}    # session -> lower bound on contiguous cached depth
        self.block_sess = {}     # id -> session counted
        self.sess_turns = {}     # session -> requests seen
        self.sess_last = {}      # session -> last request seen
        self.calls = 0
        self.sess_out = {}       # session -> output blocks cached so far
        self.out_blocks_total = 0
        self.waiting_sessions = set()

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now
        t = self.sess_turns.get(block.session)
        if t:
            k += TURN_BONUS_MS * math.log2(t)
        return k

    def on_cached(self, block, now):
        s = block.session
        if s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1
        if block.is_output:
            self.out_blocks_total += 1
            if s is not None:
                self.sess_out[s] = self.sess_out.get(s, 0) + 1
        if not block.is_output and s is not None:
            d = self.sess_depths.get(s)
            if d is None:
                d = self.sess_depths[s] = {}
                self.sess_contig[s] = 0
            d[block.depth] = d.get(block.depth, 0) + 1
            self.block_sess[block.id] = s

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.block_sess.pop(block.id, None)
        if s is not None:
            d = self.sess_depths[s]
            c = d[block.depth] - 1
            if c > 0:
                d[block.depth] = c
            else:
                del d[block.depth]
                if block.depth < self.sess_contig[s]:
                    self.sess_contig[s] = block.depth

    def cached_blocks(self, s):
        """Contiguous cached prompt blocks from the head for session s."""
        # Head blocks are often shared prompts computed by other sessions, so a
        # contiguous-from-0 walk undercounts; the count of distinct depths works better.
        d = self.sess_depths.get(s)
        return len(d) if d else 0

    def select_victims(self, n, now):
        # Blocks of sessions with a queued request are about to be reused: skip
        # them unless nothing else is left.
        victims, heap, idle = [], self.heap, self.idle
        ws, bsess, deferred = self.waiting_sessions, self.block_sess, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if ws and bsess.get(bid) in ws:
                    deferred.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        for e in deferred:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        if PROTECT_WAITING:
            self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if FCFS or len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        st = self.sess_turns
        scored = []
        for i, w in enumerate(waiting):
            cached = self.cached_blocks(w.session) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0)
            t = st.get(w.session, 0)
            if DEC_W:
                if t:
                    out = self.sess_out.get(w.session, 0) * bs / t
                else:
                    out = self.out_blocks_total * bs / max(len(st), 1)
                work += DEC_W * out
            score = work - WORK_PER_MS * (now - w.first_seen)
            score -= TURN_SCHED * st.get(w.session, 0)
            if now - w.first_seen > STARVE_MS:
                score -= 1e8
            if w.preempted:
                score -= 1e9
            scored.append((score, i))
        scored.sort()
        return [i for _, i in scored]

    def stats(self):
        return {"calls": self.calls, "sessions": len(self.sess_turns),
                "requests": sum(self.sess_turns.values()),
                "output_blocks": self.out_blocks_total}
