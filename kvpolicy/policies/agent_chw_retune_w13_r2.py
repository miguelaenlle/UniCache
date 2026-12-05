"""Joint policy: eviction keyed on output/prompt, reuse and recency; FCFS admission."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0  # extra idle lifetime per past hit
DEPTH_MS = 0.0       # extra lifetime per block of shallowness


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.n_out = 0
        self.n_hit_blocks = 0
        self.n_idle = 0
        self.hist = {}

    def key(self, block, now):
        if block.is_output:
            return (0, 0.0)
        return (1, now + HIT_BONUS_MS * min(block.hits, 8) - DEPTH_MS * block.depth)

    # ---- cache ----
    def on_idle(self, block, now):
        self.seq += 1
        self.n_idle += 1
        if block.is_output:
            self.n_out += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.n_hit_blocks += 1
        h = self.hist
        k = ("h0" if block.hits <= 1 else "h1+") + ("_s" if block.session is not None else "_n")
        h[k] = h.get(k, 0) + 1
        if was_idle and block.idle_since is not None:
            g = now - block.idle_since
            b = "gap<1s" if g < 1e3 else "gap<10s" if g < 1e4 else "gap<60s" if g < 6e4 else "gap>60s"
            h[b] = h.get(b, 0) + 1
        d = "d<64" if block.depth < 64 else "d<256" if block.depth < 256 else "d>=256"
        h[d] = h.get(d, 0) + 1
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
        return list(range(len(waiting)))

    def stats(self):
        return {"idle_events": self.n_idle, "output_idle": self.n_out, "hits": self.n_hit_blocks, **self.hist}
