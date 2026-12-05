"""Joint policy: frequency-aware LRU eviction (output blocks first, shared
prefix blocks protected), shortest-prompt-first admission with aging."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 20000.0   # each past hit keeps a block as if used this much later
MAX_HITS = 4
AGE_MS_PER_TOKEN = 10.0 # admission: 1 token of prompt weighs like this much waiting


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.n_hit = 0
        self.hit_depth = [0] * 8
        self.hits_hist = [0] * 8
        self.sess = {}
        self.turns = 0
        self.gaps = [0] * 10
        self.miss_at = []

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        st = self.sess.get(s)
        if st is None:
            self.sess[s] = [block.request, block.depth, now, 1]
            return
        if st[0] != block.request:
            # new turn of a known session: first block computed = first miss
            self.turns += 1
            gap = now - st[2]
            self.gaps[min(9, int(gap / 10000))] += 1
            self.miss_at.append(block.depth < st[1])
            st[0] = block.request
            st[3] += 1
            st[1] = block.depth
        else:
            st[1] = max(st[1], block.depth)
        st[2] = now

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = -1e18
        else:
            k = now + HIT_BONUS_MS * min(block.hits, MAX_HITS) - block.depth * 1e-3
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.n_hit += 1
        d = block.depth
        self.hit_depth[min(7, d.bit_length())] += 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            self.hits_hist[min(7, block.hits)] += 1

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
        def key(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            return (w.prompt_tokens - w.computed_tokens) * AGE_MS_PER_TOKEN - (now - w.first_seen)
        return sorted(range(len(waiting)), key=key)

    def stats(self):
        return {"hits": self.n_hit, "hit_depth_log2": self.hit_depth,
                "evicted_by_hits": self.hits_hist, "sessions": len(self.sess),
                "turns": self.turns, "gap_10s": self.gaps,
                "miss_before_prev_end": sum(self.miss_at)}
