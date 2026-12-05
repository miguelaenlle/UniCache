"""Joint policy: frequency- and session-aware eviction, shortest-prompt-first
admission with aging.

Eviction: generated-token blocks go first (never reused). Prompt blocks are
ranked by when they turned idle plus a bonus for past reuse and for belonging
to a multi-turn session, so shared prefixes and live conversations outlive
one-off prompt tails.

Admission: shorter prompts first, follow-up turns (mostly cached) earlier
still, but every ms of waiting counts as AGE tokens of credit, so nothing
waits much longer than under first come first served.
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 5000.0    # idle-time credit per past hit
MAX_HITS = 8
SHARED_MS = 0.0      # idle-time credit for a block reused at least once
DEPTH_MS = 5.0           # deeper blocks are worth less (prefix reuse)
SESSION_MS = 15000.0    # idle-time credit for blocks of multi-turn sessions
FOLLOWUP_TOKENS = 4000.0 # admission credit for a follow-up turn
AGE = 2.0               # prompt tokens of credit per ms waited


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.last_req = {}  # session -> last request seen caching blocks
        self.turns = {}     # session -> requests seen

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        k = now + HIT_BONUS_MS * min(block.hits, MAX_HITS) - block.depth * DEPTH_MS
        if block.hits:
            k += SHARED_MS
        if block.session is not None and self.turns.get(block.session, 0) >= 2:
            k += SESSION_MS
        return k

    def on_cached(self, block, now):
        sess = block.session
        if sess is not None and self.last_req.get(sess) != block.request:
            self.last_req[sess] = block.request
            self.turns[sess] = self.turns.get(sess, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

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
        if len(waiting) < 2:
            return list(range(len(waiting)))
        turns = self.turns

        def prio(i):
            w = waiting[i]
            p = w.prompt_tokens - AGE * (now - w.first_seen)
            if w.session is not None and w.session in turns:
                p -= FOLLOWUP_TOKENS
            return (not w.preempted, p)
        return sorted(range(len(waiting)), key=prio)

    def stats(self):
        return {"multi_sessions": sum(1 for t in self.turns.values() if t >= 2)}
