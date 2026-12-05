"""Output blocks first, then least recently used eviction; admission by shortest
estimated uncached prompt first, with an age guard so nobody starves."""
import heapq

from kvpolicy.api import Policy as Base

AGE_MS = 1000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}      # id -> stamp of the live heap entry
        self.seq = 0
        self.sess = {}      # session -> cached prompt blocks
        self.reordered = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess[block.session] = self.sess.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = 0 if block.is_output else 1
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if not block.is_output and s is not None:
            c = self.sess.get(s, 0) - 1
            if c > 0:
                self.sess[s] = c
            else:
                self.sess.pop(s, None)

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
        bs, sess = self.block_size, self.sess
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > AGE_MS:
                keys.append((0, w.first_seen, i))
                continue
            cached = sess.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(w.prompt_tokens - w.computed_tokens - cached, 0)
            keys.append((1, cost, i))
        keys.sort()
        out = [k[2] for k in keys]
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"reordered": self.reordered, "sessions": len(self.sess)}
