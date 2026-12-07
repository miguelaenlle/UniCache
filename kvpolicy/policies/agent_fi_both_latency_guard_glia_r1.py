"""Joint policy: LRU eviction that spares sessions with a request waiting; admission
by estimated uncached prompt tokens (shortest first), with small prompts first and
requests that waited long in arrival order before the other large ones."""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_MS = 16000.0  # waited longer than this: served before other large prompts, in arrival order
SMALL = 4096  # estimated uncached tokens at or below this: never queued behind aged requests


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # block -> session (None for output); insertion-ordered: oldest idle first
        self.waiting_sessions = set()  # sessions with a request in the last waiting queue
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        self.idle[block.id] = None if block.is_output else block.session

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] -= 1
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        # LRU, but keep the prefix of a session that has a request waiting
        ws, victims, kept = self.waiting_sessions, [], []
        for bid, sess in self.idle.items():
            if sess in ws:
                kept.append(bid)
                continue
            victims.append(bid)
            if len(victims) == n:
                return victims
        return victims + kept[:n - len(victims)]

    # ---- queue ----
    def order(self, waiting, running, now):
        bs, sb = self.block_size, self.sess_blocks
        pre, small, aged, rest = [], [], [], []
        for i, w in enumerate(waiting):
            if w.preempted:
                pre.append(i)
                continue
            cached = bs * sb.get(w.session, 0) if w.session is not None else 0
            key = w.prompt_tokens - cached
            if key <= SMALL:
                small.append((key, i))
            elif now - w.first_seen > AGE_MS:
                aged.append(i)
            else:
                rest.append((key, i))
        small.sort()
        rest.sort()
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        return pre + [i for _, i in small] + aged + [i for _, i in rest]
