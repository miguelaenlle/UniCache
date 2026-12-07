"""Three-tier LRU eviction (output, never-hit, hit); admission = preempted, then overdue requests
(oldest first), then the rest by estimated uncached prompt tokens (prompt length minus the prompt
blocks the session computed that are still cached)."""
from itertools import islice

from kvpolicy.api import Policy as Base

DEADLINE = 40000.0  # ms: a request waiting longer than this goes first


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}     # idle generated-token blocks, oldest idle first
        self.idle = {}    # never-reused idle prompt blocks, oldest idle first
        self.reused = {}  # idle blocks that were hit at least once, oldest idle first
        self.sess = {}    # session -> cached prompt blocks it computed

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess[block.session] = self.sess.get(block.session, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
        elif block.hits:
            self.reused[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.reused.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.reused.pop(block.id, None)
        s = block.session
        if not block.is_output and s is not None:
            c = self.sess.get(s, 0) - 1
            if c > 0:
                self.sess[s] = c
            else:
                self.sess.pop(s, None)

    def select_victims(self, n, now):
        victims = list(islice(self.out, n))
        if len(victims) < n:
            victims += islice(self.idle, n - len(victims))
        if len(victims) < n:
            victims += islice(self.reused, n - len(victims))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        late, rest = [], []
        bs, sess = self.block_size, self.sess
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > DEADLINE:
                late.append((not w.preempted, w.first_seen, i))
            else:
                c = 0 if w.session is None else sess.get(w.session, 0)
                rest.append((max(0, w.prompt_tokens - c * bs), w.first_seen, i))
        late.sort()
        rest.sort()
        return [x[-1] for x in late] + [x[-1] for x in rest]
