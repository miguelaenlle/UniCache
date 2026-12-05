"""Joint policy: value-weighted LRU eviction, shortest-estimated-work-first
admission with aging.

Eviction: generated-token blocks go first (never reused). Prompt blocks are
ranked by when they turned idle plus a bonus for blocks that have been reused
(shared prefixes) and for blocks of sessions that have come back before.

Admission: requests are ordered by an estimate of the prompt tokens they will
actually compute (prompt minus what the session probably has cached), minus
an aging credit so nobody waits too long.
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 5000.0       # per reuse, capped
HIT_CAP = 3
SESSION_BONUS_MS = 5000.0   # session already had 2+ requests
AGE_TOKENS_PER_MS = 1.5     # aging credit for queued requests
MAX_WAIT_MS = 10000.0
MAX_KEPT = 4096             # cap on blocks passed over per eviction call      # past this, strict first come first served


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_reqs = {}     # session -> set of request ids (capped)
        self.sess_blocks = {}   # session -> number of cached prompt blocks
        self.n_hits = 0
        self.waiting_sessions = set()

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        if len(reqs) < 3:
            reqs.add(block.request)
        self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def key(self, block, now):
        if block.is_output:
            return now - 1e12
        k = now + HIT_BONUS_MS * min(block.hits, HIT_CAP)
        s = block.session
        if s is not None and len(self.sess_reqs.get(s, ())) >= 2:
            k += SESSION_BONUS_MS
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        # deeper blocks first among equal keys (tail before head)
        heapq.heappush(self.heap, (self.key(block, now), -block.depth, self.seq, block.id, block.stamp,
                                   None if block.is_output else block.session))

    def on_hit(self, block, now, was_idle):
        self.n_hits += 1
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        # blocks of sessions with a queued request are about to be reused:
        # pass over them unless nothing else is left
        victims, heap, idle, waiting = [], self.heap, self.idle, self.waiting_sessions
        kept = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            if idle.get(e[3]) != e[4]:
                continue
            if e[5] is not None and e[5] in waiting and len(kept) < MAX_KEPT:
                kept.append(e)
                continue
            del idle[e[3]]
            victims.append(e[3])
        for e in kept:
            if len(victims) < n:
                del idle[e[3]]
                victims.append(e[3])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        urgent, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if w.preempted or age >= MAX_WAIT_MS:
                urgent.append(i)
                continue
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0)
            rest.append((work - AGE_TOKENS_PER_MS * age, i))
        rest.sort()
        return urgent + [i for _, i in rest]

    def stats(self):
        return {"sessions": len(self.sess_reqs), "hits": self.n_hits,
                "multi": sum(1 for r in self.sess_reqs.values() if len(r) >= 2)}
