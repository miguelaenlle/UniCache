"""Never-hit prompt blocks evicted first, then reused ones, LRU inside each. Admission:
cache-aware shortest-first; requests that have waited longer than CAP go first
in arrival order."""
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

CAP = 275000.0  # ms; older requests go first, FCFS


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # never-hit blocks, oldest idle first
        self.shared = {}  # reused blocks and multi-turn sessions' blocks, oldest idle first
        self.last = {}  # session -> last request that cached a block
        self.multi = set()  # sessions seen with two or more requests
        self.sess = defaultdict(int)  # session -> cached prompt blocks

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            r = self.last.get(s)
            if r != block.request:
                if r is not None:
                    self.multi.add(s)
                self.last[s] = block.request
            if not block.is_output:
                self.sess[s] += 1

    def on_idle(self, block, now):
        if block.hits or block.session in self.multi:
            self.shared[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.shared.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.shared.pop(block.id, None)
        if not block.is_output and block.session is not None:
            self.sess[block.session] -= 1

    def select_victims(self, n, now):
        v = list(islice(self.idle, n))
        if len(v) < n:
            v.extend(islice(self.shared, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        bs, sess = self.block_size, self.sess
        old, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if age > CAP:
                old.append((w.first_seen, i))
            else:
                c = sess.get(w.session, 0) * bs if w.session is not None else 0
                rest.append((max(w.prompt_tokens - c, 0), i))
        old.sort()
        rest.sort()
        return [i for _, i in old] + [i for _, i in rest]
