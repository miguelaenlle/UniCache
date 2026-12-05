"""Joint policy.

Eviction: generated-token blocks first (never reused), then least recently
idle prompt blocks, except blocks of sessions with a request in the queue,
which are kept until nothing else is left.

Admission: requests waiting longer than AGE_LIMIT_MS (and preempted ones) go
first, oldest first; the rest by estimated prefill work (prompt minus what
their session still has cached) net of time waited."""
import heapq

from kvpolicy.api import Policy as Base

AGE_LIMIT_MS = 2000.0  # waiting longer than this goes to the front, oldest first
TOKENS_PER_MS = 8.0    # converts prefill tokens to a wait-equivalent
HIT_BONUS_MS = 3000.0    # a block reused at least once counts as idle this much later
PROTECT_WAITING = True  # keep blocks of sessions that have a request waiting


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> (stamp, session) of the live heap entry
        self.seq = 0
        self.cached = {}         # session -> cached prompt blocks
        self.waiting_sessions = set()
        self.calls = 0
        self.reordered = 0
        self.deferred = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.cached[s] = self.cached.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = (block.stamp, block.session)
        if block.is_output:
            key = -1e15 + now
        elif block.hits:
            key = now + HIT_BONUS_MS
        else:
            key = now
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.cached.get(s, 0) - 1
            if c > 0:
                self.cached[s] = c
            else:
                self.cached.pop(s, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        ws = self.waiting_sessions if PROTECT_WAITING else ()
        held = []
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            bid, stamp = entry[2], entry[3]
            live = idle.get(bid)
            if live is None or live[0] != stamp:
                continue
            if live[1] is not None and live[1] in ws:
                held.append(entry)
                continue
            del idle[bid]
            victims.append(bid)
        if len(victims) < n:
            # nothing else left: give up protected blocks, oldest first
            held.sort()
            k = n - len(victims)
            for entry in held[:k]:
                del idle[entry[2]]
                victims.append(entry[2])
            held = held[k:]
        for entry in held:
            heapq.heappush(heap, entry)
        self.deferred += len(held)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        cached, bs = self.cached, self.block_size

        def key(i):
            w = waiting[i]
            age = now - w.first_seen
            if w.preempted or age > AGE_LIMIT_MS:
                return (0, w.first_seen)
            todo = w.prompt_tokens - max(w.computed_tokens, cached.get(w.session, 0) * bs)
            return (1, max(todo, 0) / TOKENS_PER_MS - age)

        out = sorted(range(len(waiting)), key=key)
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"order_calls": self.calls, "reordered": self.reordered,
                "deferred": self.deferred}
