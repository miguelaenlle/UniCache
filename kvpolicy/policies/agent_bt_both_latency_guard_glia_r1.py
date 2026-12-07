"""Joint policy: eviction ranked by a key fixed when a block turns idle
(output blocks first, then LRU with a bonus for reused / multi-turn prefixes);
admission by shortest predicted output, with a wait cap."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

SESSION_BONUS_MS = 30000.0  # prompt blocks of sessions with >1 request live longer
RESERVE_BLOCKS = 768        # room left for running requests to grow
CAP_MS = 900000.0           # waited this long (or preempted): first come first served at the head
# prior mean output blocks: prompt <512, 512-2k, 2k-4k, >=4k, follow-up turn
PRIOR_OUT = [500.0, 200.0, 125.0, 105.0, 60.0]
PRIOR_W = 20


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.live = 0   # cached blocks currently in the cache
        self.sess_reqs = defaultdict(int)  # session -> requests seen
        self.req_turn = {}                 # request -> turn index (1-based)
        self.req_prompt = {}               # request -> prompt tokens
        self.req_out = defaultdict(int)    # request -> output blocks cached
        self.done = set()
        # online mean output blocks per class (prompt bucket, or follow-up turn)
        self.cls_sum = [PRIOR_W * m for m in PRIOR_OUT]
        self.cls_n = [PRIOR_W] * len(PRIOR_OUT)

    # ---- cache ----
    def key(self, b, now):
        if b.is_output:
            return now - 1e12
        k = now
        if b.session is not None and self.sess_reqs.get(b.session, 0) > 1:
            k += SESSION_BONUS_MS
        return k

    def on_cached(self, b, now):
        self.live += 1
        if b.is_output:
            self.req_out[b.request] += 1

    def on_idle(self, b, now):
        self.seq += 1
        self.idle[b.id] = b.stamp
        heapq.heappush(self.heap, (self.key(b, now), self.seq, b.id, b.stamp))
        r = b.request
        if b.is_output and r not in self.done and r in self.req_turn:
            # first idle output block: the request has ended
            self.done.add(r)
            c = self.cls(self.req_prompt[r], self.req_turn[r])
            self.cls_sum[c] += self.req_out[r]
            self.cls_n[c] += 1

    def on_hit(self, b, now, was_idle):
        self.idle.pop(b.id, None)

    def on_evicted(self, b, now):
        self.live -= 1
        self.idle.pop(b.id, None)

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
        for w in waiting:
            r = w.request
            if r not in self.req_turn:
                s = w.session
                if s is not None:
                    self.sess_reqs[s] += 1
                    t = self.sess_reqs[s]
                else:
                    t = 1
                self.req_turn[r] = t
                self.req_prompt[r] = w.prompt_tokens
        # shortest predicted output first; anyone waiting longer than CAP_MS
        # goes ahead of all others
        cutoff = now - CAP_MS
        keys = []
        for i, w in enumerate(waiting):
            if w.first_seen <= cutoff or w.preempted:
                keys.append((0, 0.0, w.first_seen, i))
            else:
                c = self.cls(w.prompt_tokens, self.req_turn[w.request])
                keys.append((2, self.cls_sum[c] / self.cls_n[c], w.first_seen, i))
        keys.sort()
        # fit-aware: a request under the cap that would not fit in the blocks
        # not held by running requests goes to the back, so it does not block
        # smaller ones behind it. Requests over the cap keep their place.
        free = self.capacity_blocks - (self.live - len(self.idle))
        bs = self.block_size
        out, back = [], []
        for k in keys:
            i = k[-1]
            w = waiting[i]
            need = (w.prompt_tokens + bs - 1) // bs + self.req_out.get(w.request, 0)
            if k[0] == 2 and need + RESERVE_BLOCKS > free:
                back.append(i)
            else:
                out.append(i)
                free -= need
        return out + back

    def cls(self, prompt, turn):
        if turn > 1:
            return 4
        return 0 if prompt < 512 else 1 if prompt < 2048 else 2 if prompt < 4096 else 3
