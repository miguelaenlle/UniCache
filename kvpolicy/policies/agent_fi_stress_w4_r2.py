"""Joint policy: output-first then LRU eviction (session-aware), and
shortest-estimated-uncached-prompt-first admission with aging."""
import heapq

from kvpolicy.api import Policy as Base

AGING = 0.6
HIT_BONUS = 0.0  # ms of extra life per past reuse
DEPTH_W = 0.0    # ms earlier eviction per block of depth
SMALL_BLOCKS = 32  # prompts shorter than this (blocks) are rarely reused
SMALL_PEN = 1e9
MULTI_BONUS = 0.0  # ms of extra life for sessions seen with 2+ requests
OUT_W = 5.0     # priority tokens per predicted output token


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}       # id -> stamp
        self.seq = 0
        self.sess_blocks = {}  # session -> live prompt blocks in cache
        self.sess_of = {}      # block id -> session (prompt blocks only)
        self.req_depth = {}    # request -> deepest prompt block
        self.sess_reqs = {}    # session -> requests seen
        self.out_blocks = 0    # output blocks cached, all requests
        self.n_reqs = 0        # requests whose first prompt block was computed
        self.sess_out = {}     # session -> output blocks cached
        self.sess_n = {}       # session -> requests with output blocks
        self.out_reqs = {}     # requests seen producing output

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks += 1
            r, s = block.request, block.session
            if r not in self.out_reqs:
                self.out_reqs[r] = None
                self.n_reqs += 1
                if len(self.out_reqs) > 2048:
                    self.out_reqs.clear()
                if s is not None:
                    self.sess_n[s] = self.sess_n.get(s, 0) + 1
            if s is not None:
                self.sess_out[s] = self.sess_out.get(s, 0) + 1
            return
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_of[block.id] = s
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = -1e18
        else:
            # LRU, but deeper blocks of the same moment go first (tail first)
            r = block.request
            d = self.req_depth.get(r)
            if d is None:
                # first block to turn idle is the prompt's tail
                d = self.req_depth[r] = block.depth
                if len(self.req_depth) > 4096:
                    self.req_depth.clear()
                    self.req_depth[r] = d
            k = now + HIT_BONUS * min(block.hits, 3) - DEPTH_W * block.depth
            if d < SMALL_BLOCKS:
                k -= SMALL_PEN
            s = block.session
            if s is not None:
                rs = self.sess_reqs.get(s)
                if rs is None:
                    rs = self.sess_reqs[s] = set()
                rs.add(r)
                if len(rs) >= 2:
                    k += MULTI_BONUS
            else:
                k -= MULTI_BONUS
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.sess_of.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks.get(s, 1) - 1
            if c <= 0:
                self.sess_blocks.pop(s, None)
            else:
                self.sess_blocks[s] = c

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
        bs = self.block_size
        sb = self.sess_blocks
        so, sn = self.sess_out, self.sess_n
        gmean = bs * self.out_blocks / self.n_reqs if self.n_reqs else 200.0
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = sb.get(s, 0) * bs if s is not None else 0
            n = sn.get(s, 0) if s is not None else 0
            # predicted output tokens: session mean shrunk toward global mean
            out = (bs * so.get(s, 0) + gmean) / (n + 1) if n else gmean
            cost = max(w.prompt_tokens - cached, 0) + OUT_W * out
            keys.append((cost - AGING * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"sessions_cached": len(self.sess_blocks),
                "mean_out_tokens": self.block_size * self.out_blocks / max(self.n_reqs, 1),
                "out_reqs": self.n_reqs}
