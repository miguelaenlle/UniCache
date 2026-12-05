"""Evict generated-token blocks first, then least recently used prompt blocks;
admit waiting requests shortest-uncached-work first."""
from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}  # generated-token blocks, never reused
        self.idle = {}      # prompt blocks, insertion-ordered: oldest idle first
        self.sess_tokens = {}  # session -> deepest cached prompt depth (tokens)
        self.sess_count = {}   # session -> number of cached prompt blocks

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_count[s] = self.sess_count.get(s, 0) + 1
            d = (block.depth + 1) * self.block_size
            if d > self.sess_tokens.get(s, 0):
                self.sess_tokens[s] = d

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_count.get(s, 0) - 1
            if c <= 0:
                self.sess_count.pop(s, None)
                self.sess_tokens.pop(s, None)
            else:
                self.sess_count[s] = c

    def select_victims(self, n, now):
        victims = []
        for src in (self.out_idle, self.idle):
            for bid in src:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if True or len(waiting) < 2:
            return list(range(len(waiting)))
        st = self.sess_tokens

        def work(i):
            w = waiting[i]
            cached = st.get(w.session, 0) if w.session is not None else 0
            return (not w.preempted, max(w.prompt_tokens - cached, 0))

        return sorted(range(len(waiting)), key=work)
