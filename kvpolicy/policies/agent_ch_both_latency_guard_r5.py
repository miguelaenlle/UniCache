"""Joint policy.

Eviction: generated-token blocks first, then blocks of short prompts (never reused
here), then long-prompt blocks by recency plus a bonus per reuse.
Admission: shortest prompt first (long prompts here also generate ~40x more
tokens), with an age guard so no request waits much longer than under FCFS."""
import heapq

from kvpolicy.api import Policy as Base

AGE_MS = 3000.0         # a request waiting this long is admitted in arrival order
LONG_TOKENS = 2048      # long prompts never go ahead of short ones
HIT_BONUS_MS = 20000.0 # each reuse of a block counts as this much more recent
TAIL_BLOCKS = 16        # the last blocks of a prompt are its own question, not shared
SHORT_BLOCKS = 64      # blocks of prompts shorter than this are never reused here


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp of the live heap entry
        self.seq = 0
        self.req_depth = {}   # request -> prompt blocks computed

    # ---- cache ----
    def on_cached(self, block, now):
        r = block.request
        if not block.is_output and block.depth >= self.req_depth.get(r, 0):
            self.req_depth[r] = block.depth + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -2e18
        elif not block.hits and (
                self.req_depth.get(block.request, 0) - block.depth <= TAIL_BLOCKS
                or self.req_depth.get(block.request, 0) < SHORT_BLOCKS):
            key = -1e18 + now
        else:
            key = now + HIT_BONUS_MS * block.hits
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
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
        old, young, old_long, young_long = [], [], [], []
        for i, w in enumerate(waiting):
            aged = w.preempted or now - w.first_seen >= AGE_MS
            if w.prompt_tokens >= LONG_TOKENS:
                (old_long if aged else young_long).append(i)
            else:
                (old if aged else young).append(i)
        young.sort(key=lambda i: waiting[i].prompt_tokens)
        young_long.sort(key=lambda i: waiting[i].prompt_tokens)
        return old + young + old_long + young_long
