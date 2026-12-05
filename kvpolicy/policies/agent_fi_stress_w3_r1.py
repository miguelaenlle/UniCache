"""Joint policy: session-aware eviction + cheapest-uncached-prefill-first admission.

Eviction: output blocks first (never reused), then idle prompt blocks in LRU
order, skipping blocks of sessions that have a request waiting in the queue.
Admission: preempted first, then by estimated uncached prompt tokens minus an
aging credit for time spent waiting.
"""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.1
LOYAL_TURNS = 10 ** 9  # sessions with this many requests are evicted last  # waiting 1 s offsets 1000 uncached tokens


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle output blocks, oldest first
        self.idle = {}       # idle prompt blocks, oldest first -> session
        self.sess_blocks = defaultdict(int)  # live cached prompt blocks per session
        self.waiting_sessions = set()
        self.sess_turns = defaultdict(int)  # requests seen computing blocks, per session
        self.seen_req = set()

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1
            if block.request not in self.seen_req:
                self.seen_req.add(block.request)
                self.sess_turns[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            c = self.sess_blocks.get(block.session, 0) - 1
            if c > 0:
                self.sess_blocks[block.session] = c
            else:
                self.sess_blocks.pop(block.session, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        protected = self.waiting_sessions
        turns = self.sess_turns
        skipped, loyal = [], []
        for bid, sess in self.idle.items():
            if len(victims) >= n:
                return victims
            if sess is not None:
                if sess in protected:
                    skipped.append(bid)
                    continue
                if turns.get(sess, 0) >= LOYAL_TURNS:
                    loyal.append(bid)
                    continue
            victims.append(bid)
        for bid in loyal:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        for bid in skipped:
            if len(victims) >= n:
                break
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        bs = self.block_size
        sb = self.sess_blocks

        def key(i):
            w = waiting[i]
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(w.prompt_tokens - cached, 0)
            return (0 if w.preempted else 1, cost - AGE_TOKENS_PER_MS * (now - w.first_seen))

        return sorted(range(len(waiting)), key=key)
