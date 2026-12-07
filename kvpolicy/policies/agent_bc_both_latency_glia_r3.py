"""Joint policy.

Eviction: idle blocks by class (generated or never-hit prompt < never-hit prompt
of a session that has had >= 2 requests < prompt hit before), least recently idle
first within a class.
Admission: shortest uncached prompt first; a session's cached prompt tokens do
not count.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = {}  # session -> its prompt blocks still cached
        self.sess_turn = {}  # session -> requests seen
        self.seen = set()

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = self.sess_blocks
            s[block.session] = s.get(block.session, 0) + 1

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            rank = 0
        elif block.hits:
            rank = 2
        elif block.session is not None and self.sess_turn.get(block.session, 0) >= 2:
            rank = 1
        else:
            rank = 0
        heapq.heappush(self.heap, (rank, now, self.seq, block.id, block.stamp))

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = self.sess_blocks
            c = s.get(block.session, 0) - 1
            if c > 0:
                s[block.session] = c
            else:
                s.pop(block.session, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            if idle.get(e[3]) == e[4]:
                del idle[e[3]]
                victims.append(e[3])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs, sb = self.block_size, self.sess_blocks
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                self.sess_turn[w.session] = self.sess_turn.get(w.session, 0) + 1

        def key(i):
            w = waiting[i]
            return w.prompt_tokens - min(w.prompt_tokens, sb.get(w.session, 0) * bs)
        return sorted(range(len(waiting)), key=key)
