"""Session-aware joint policy.

Eviction: generated-token blocks first, then blocks of sessions seen with a
single request so far (mostly one-shot traffic), then multi-turn session
blocks; least recently idle first within each tier. Prompt blocks of a
session that has a request in the queue are kept as long as anything else
can go.

Admission: follow-up turns of known sessions (they count toward the score and
mostly hit the cache) go first, shortest estimated uncached prompt first;
then short new prompts (multi-turn sessions mostly open with one); other new
requests, shortest first, only while the batch keeps a few slots spare.
"""
import heapq
import statistics

from kvpolicy.api import Policy as Base

NEW_PENALTY = 1e9  # short new requests rank as if this many tokens longer than follow-ups
SHORT = 200      # first-turn prompts this short are mostly the start of a multi-turn session
RESERVE_AT = 26    # other new requests are admitted only while fewer than this many run
REST_PER_PASS = 1  # and at most this many per pass, to spread their prefill


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp of the live heap entry
        self.seq = 0
        self.turns = {}       # session -> distinct requests seen
        self.seen = set()     # request ids seen in the queue
        self.cached = {}      # session -> deepest cached prompt block + 1
        self.queued = set()   # sessions with a request waiting
        # measurements
        self.first_len = {}
        self.prev = {}
        self.ev = [0, 0, 0]
        self.spared = 0
        self.wait = [[0, 0.0], [0, 0.0], [0, 0.0]]  # follow-up, short new, other: [n, total ms]

    # ---- cache ----
    def _tier(self, block):
        if block.is_output:
            return 0
        if block.session is None or self.turns.get(block.session, 1) < 2:
            return 1
        return 2

    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            if block.depth + 1 > self.cached.get(s, 0):
                self.cached[s] = block.depth + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = None if block.is_output else block.session
        heapq.heappush(self.heap, (self._tier(block), now, self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.ev[self._tier(block)] += 1
        s = block.session
        if s is not None and not block.is_output and block.depth < self.cached.get(s, 0):
            self.cached[s] = block.depth

    def select_victims(self, n, now):
        victims, heap, idle, queued = [], self.heap, self.idle, self.queued
        spared = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            if idle.get(e[3]) != e[4]:
                continue
            if e[5] is not None and e[5] in queued:
                spared.append(e)
                continue
            del idle[e[3]]
            victims.append(e[3])
        self.spared += len(spared)
        for e in spared:
            if len(victims) < n:      # nothing else left: give up protection
                del idle[e[3]]
                victims.append(e[3])
            else:
                heapq.heappush(heap, e)
        if len(heap) > 4 * self.capacity_blocks:
            self.heap = [e for e in heap if idle.get(e[3]) == e[4]]
            heapq.heapify(self.heap)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        turns, seen = self.turns, self.seen
        bs = self.block_size
        follow, rest = [], []
        queued = set()
        for i, w in enumerate(waiting):
            s = w.session
            if w.request not in seen:
                seen.add(w.request)
                if s is not None:
                    turns[s] = turns.get(s, 0) + 1
                    if turns[s] == 1:
                        self.first_len[s] = w.prompt_tokens
            if s is not None:
                queued.add(s)
            if s is not None and turns[s] >= 2:
                left = w.prompt_tokens - self.cached.get(s, 0) * bs
                follow.append((left if left > 0 else 0, w.first_seen, i))
            elif w.prompt_tokens <= SHORT:
                follow.append((w.prompt_tokens + NEW_PENALTY, w.first_seen, i))
            else:
                rest.append((w.prompt_tokens, w.first_seen, i))
        self.queued = queued
        self._measure(waiting, follow, rest, now)
        follow.sort()
        out = [i for _, _, i in follow]
        # keep spare slots for follow-up turns: admit other new requests only
        # while the batch has room beyond the reserve
        room = min(RESERVE_AT - running - len(out), REST_PER_PASS)
        if room > 0:
            rest.sort()
            out += [i for _, _, i in rest[:room]]
        return out

    def _measure(self, waiting, follow, rest, now):
        cur = {}
        for k, _, i in follow:
            cur[waiting[i].request] = (0 if k < NEW_PENALTY else 1, waiting[i].first_seen)
        for _, f, i in rest:
            cur[waiting[i].request] = (2, f)
        for r, (c, f) in self.prev.items():
            if r not in cur:
                self.wait[c][0] += 1
                self.wait[c][1] += now - f
        self.prev = cur

    def stats(self):
        t = list(self.turns.values())
        m = [self.first_len[s] for s, x in self.turns.items() if x > 1]
        o = [self.first_len[s] for s, x in self.turns.items() if x == 1]
        q = lambda v: [round(x) for x in statistics.quantiles(v, n=10)] if len(v) > 10 else v
        return {"multi_first_len": q(m), "single_len": q(o),
                "ev_by_tier": self.ev, "spared": self.spared,
                "wait_n_ms": [[n, round(t / n) if n else 0] for n, t in self.wait],
                "sessions": len(t), "multi": sum(1 for x in t if x > 1)}
