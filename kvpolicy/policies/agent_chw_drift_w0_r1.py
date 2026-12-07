"""Cache-aware admission with LRU eviction.

Eviction: least recently idle block first.
Admission: cheapest estimated uncached prompt first, with aging so long waits
are not starved; past a hard wait, arrival order. A request with no cached
session blocks (all turn-1 requests) is estimated at its full prompt length."""
from kvpolicy.api import Policy as Base


class Policy(Base):
    AGING = 0.001       # tokens of priority gained per ms waited
    HARD_WAIT = 2.6e6   # ms; beyond this a request goes first, in arrival order

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}          # insertion-ordered: oldest idle first
        self.sess_blocks = {}   # session -> cached prompt blocks it computed

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            c = self.sess_blocks.get(block.session, 0) - 1
            if c > 0:
                self.sess_blocks[block.session] = c
            else:
                self.sess_blocks.pop(block.session, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle:
            victims.append(bid)
            if len(victims) >= n:
                break
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        sb = self.sess_blocks
        bs = self.block_size
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = min(w.prompt_tokens, sb.get(s, 0) * bs) if s is not None else 0
            wait = now - w.first_seen
            if wait > self.HARD_WAIT:
                keys.append((0, w.first_seen, i))
            else:
                keys.append((1, (w.prompt_tokens - cached) - self.AGING * wait, i))
        keys.sort()
        return [k[2] for k in keys]
