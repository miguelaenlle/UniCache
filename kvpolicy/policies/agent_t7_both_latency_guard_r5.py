"""Joint policy: session-aware LRU eviction, and cache-aware admission
(fewest uncached prompt tokens first, with aging so no request waits too long).

Eviction: generated-token blocks first (never reused); prompt blocks in LRU
order, but moved earlier for sessions whose past gaps between requests were
long, and kept for sessions that have a request waiting in the queue.

Admission: the policy tracks, per session, which of its prompt blocks are
still cached, to estimate how much of a waiting request's prompt must be
computed, and admits the cheapest first. Anyone waiting 4 s goes first."""
import heapq
import math

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.cached = {}  # session -> {depth: count of cached prompt blocks}
        self.urgent_ms = params.get("urgent_ms", 4000.0)
        self.waiting = set()  # sessions in the queue at the last `order` call
        # session -> [last request, last idle time, sum log gap, gaps seen]
        self.sess = {}
        self.log_gap = [0.0, 0]  # sum and count of log gaps, all sessions
        self.k = params.get("k", -0.25)  # LRU shift per ms of predicted gap
        self.slope = params.get("slope", 0.65)  # trust in a session's own history
        self.n_urgent = 0
        self.n_kept = 0
        self.n_calls = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            d = self.cached.setdefault(block.session, {})
            d[block.depth] = d.get(block.depth, 0) + 1
            s = self.sess.get(block.session)
            if s is None:
                self.sess[block.session] = [block.request, None, 0.0, 0]
            elif s[0] != block.request:
                # the session's next request: record the gap since the last one ended
                s[0] = block.request
                if s[1] is not None:
                    lg = math.log(max(now - s[1], 1.0))
                    self.log_gap[0] += lg
                    self.log_gap[1] += 1
                    s[2] += lg
                    s[3] += 1

    def _pred_gap(self, s):
        """Predicted gap (ms) before the session's next request: its mean log
        gap, shrunk toward the global mean (log gaps correlate about 0.34
        from one request to the next)."""
        lg = self.log_gap
        g = lg[0] / lg[1] if lg[1] else 9.4
        if s is None or not s[3]:
            return math.exp(g)
        return math.exp(g + self.slope * (s[2] / s[3] - g))

    def on_idle(self, block, now):
        """Output blocks go first. Prompt blocks: LRU, moved earlier for
        sessions expected to return late (k < 0); tail before head."""
        if block.is_output:
            key = (0, 0.0, 0)
        else:
            s = self.sess.get(block.session)
            if s is not None:
                s[1] = now
            key = (1, now + self.k * self._pred_gap(s), -block.depth)
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            d = self.cached.get(block.session)
            if d is not None:
                c = d.get(block.depth, 0) - 1
                if c > 0:
                    d[block.depth] = c
                else:
                    d.pop(block.depth, None)

    def select_victims(self, n, now):
        """Smallest key first, but blocks of sessions waiting in the queue go last."""
        victims, heap, idle, waiting = [], self.heap, self.idle, self.waiting
        kept = []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            if idle.get(bid) != stamp:
                continue
            if entry[4] in waiting:
                kept.append(entry)
                continue
            del idle[bid]
            victims.append(bid)
        while kept and len(victims) < n:
            entry = kept.pop(0)
            del idle[entry[2]]
            victims.append(entry[2])
        for entry in kept:
            heapq.heappush(heap, entry)
        self.n_kept += len(kept)
        return victims

    # ---- queue ----
    def _cached_tokens(self, session, prompt_tokens):
        d = self.cached.get(session)
        if not d:
            return 0
        limit = prompt_tokens // self.block_size
        k = min(d)  # blocks below the session's own are assumed shared and cached
        if k > limit:
            return 0
        while k < limit and k in d:
            k += 1
        return k * self.block_size

    def order(self, waiting, running, now):
        self.n_calls += 1
        self.waiting = {w.session for w in waiting}
        urgent, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen >= self.urgent_ms:
                urgent.append(i)
            else:
                cost = w.prompt_tokens - self._cached_tokens(w.session, w.prompt_tokens)
                rest.append((cost, i))
        self.n_urgent += len(urgent)
        rest.sort()
        return urgent + [i for _, i in rest]

    def stats(self):
        return {"order_calls": self.n_calls, "urgent_slots": self.n_urgent,
                "kept_from_eviction": self.n_kept}
