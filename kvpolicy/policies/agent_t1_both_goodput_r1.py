"""Joint policy: output-first LRU eviction; admission favours requests that can
still make the 2 s TTFT target, cheapest uncached prefill first."""
import heapq
import statistics

from kvpolicy.api import Policy as Base

TTFT_MS = 2000.0  # waiting longer than this: unlikely to make 2 s, served last
MAX_RUN = 29       # starting cap on running requests
CTRL = True        # adapt the cap so passes average PASS_MS
PASS_MS = 46.0
CAP_MIN = 5.0
TURN_MS = 5000.0 # eviction: each turn a session has had buys it this much
TURN_CAP = 20
SIZE_TOK = 0    # if nonzero, count units of session prompt length instead of turns
GAP_W = 0.0       # eviction: a session's mean gap between turns costs it this much
GAP_DEFAULT = 15000.0
BURST_SLOTS = 8
BURST_WAIT_MS = 800.0
DEPTH_MS = 0.0   # eviction: each block of depth brings a block's turn forward this much
WAIT_W = 2.0       # admission: tokens of uncached prefill one ms of waiting offsets


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # idle output blocks, oldest first
        self.idle = {}       # idle prompt blocks, oldest first
        self.sess = {}       # session -> {depth: live cached prompt blocks}
        self.n_hopeless = 0
        self.n_calls = 0
        self.seen, self.pre, self.last_arrival = {}, {}, {}
        self.gaps, self.prompts = [], []
        self.run_hist = [0] * 40
        self.held = self.max_held = 0
        self.waiting_sessions = set()
        self.heap, self.seq, self.turns = [], 0, {}
        self.n_capped = 0
        self.last_now, self.ewma, self.cap = None, 40.0, float(MAX_RUN)
        self.dt_hist = [0] * 40
        self.cap_hist = [0] * 33
        self.plen = {}       # session -> prompt length of its latest request
        self.gap_sum = {}    # session -> [sum of gaps between arrivals, count]

    # ---- cache ----
    def on_cached(self, block, now):
        self.held += 1
        if not block.is_output and block.session is not None:
            d = self.sess.setdefault(block.session, {})
            d[block.depth] = d.get(block.depth, 0) + 1

    def on_idle(self, block, now):
        self.held -= 1
        if block.is_output:
            self.out_idle[block.id] = None
        else:
            s = block.session
            self.idle[block.id] = (block.stamp, s)
            self.seq += 1
            g = self.gap_sum.get(s)
            gap = g[0] / g[1] if g else GAP_DEFAULT
            units = self.turns.get(s, 1) if SIZE_TOK == 0 else self.plen.get(s, 0) / SIZE_TOK
            bonus = TURN_MS * min(units, TURN_CAP) - GAP_W * gap - DEPTH_MS * block.depth
            heapq.heappush(self.heap, (now + bonus, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.held += 1
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            d = self.sess.get(block.session)
            if d is not None:
                c = d.get(block.depth, 0) - 1
                if c > 0:
                    d[block.depth] = c
                else:
                    d.pop(block.depth, None)
                    if not d:
                        del self.sess[block.session]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        # spare the prefixes of sessions that have a request waiting
        prot = self.waiting_sessions
        heap, idle = self.heap, self.idle
        spared = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            v = idle.get(bid)
            if v is None or v[0] != e[3]:
                continue
            if v[1] in prot:
                spared.append(e)
            else:
                del idle[bid]
                victims.append(bid)
        for e in spared:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    def cached_blocks(self, session, limit):
        d = self.sess.get(session)
        if not d:
            return 0
        k = 0
        while k < limit and k in d:
            k += 1
        return k

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_calls += 1
        bs = self.block_size
        live, late = [], []
        for i, w in enumerate(waiting):
            need = w.prompt_tokens // bs
            miss = w.prompt_tokens - self.cached_blocks(w.session, need) * bs
            if now - w.first_seen > TTFT_MS:
                late.append((w.first_seen, i))
            else:
                live.append((miss - WAIT_W * (now - w.first_seen), w.first_seen, i))
        live.sort()
        late.sort()
        self.n_hopeless += len(late)
        for w in waiting:
            if w.request not in self.seen:
                self.seen[w.request] = 1
                self.turns[w.session] = self.turns.get(w.session, 0) + 1
                self.plen[w.session] = w.prompt_tokens
                last = self.last_arrival.get(w.session)
                if last is not None:
                    self.gaps.append(w.first_seen - last)
                    g = self.gap_sum.setdefault(w.session, [0.0, 0])
                    g[0] += w.first_seen - last
                    g[1] += 1
                self.last_arrival[w.session] = w.first_seen
                self.prompts.append(w.prompt_tokens)
            if w.preempted and w.request not in self.pre:
                self.pre[w.request] = 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        self.run_hist[min(running, 39)] += 1
        self.max_held = max(self.max_held, self.held)
        # pass time = gap between calls; steer the running cap toward PASS_MS
        if self.last_now is not None:
            dt = now - self.last_now
            if dt < 1000.0:
                self.dt_hist[min(int(dt // 10), 39)] += 1
                self.ewma += 0.1 * (dt - self.ewma)
                if CTRL:
                    step = 0.05 if self.ewma < PASS_MS else -0.05
                    self.cap = min(32.0, max(CAP_MIN, self.cap + step))
        self.last_now = now
        self.cap_hist[int(self.cap)] += 1
        free = max(0, int(self.cap) - running)
        # batch admissions: prefill in few passes rather than many small ones
        if live and free < BURST_SLOTS and len(live) >= free:
            oldest = min(x[1] for x in live)
            if now - oldest < BURST_WAIT_MS:
                self.n_capped += 1
                return []
        res = [x[-1] for x in live] + [x[-1] for x in late]
        return res[:free]

    def stats(self):
        q = statistics.quantiles
        return {"late_seen": self.n_hopeless, "calls": self.n_calls,
                "capped": self.n_capped,
                "sessions": len(self.sess), "requests": len(self.seen),
                "preempted": len(self.pre), "max_held": self.max_held,
                "run_hist": self.run_hist, "dt_hist_10ms": self.dt_hist,
                "cap_hist": self.cap_hist,
                "sessions_total": len(self.last_arrival),
                "gap_q": q(self.gaps, n=10) if len(self.gaps) > 10 else None,
                "prompt_q": q(self.prompts, n=10) if len(self.prompts) > 10 else None}
