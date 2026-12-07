"""Tiered eviction: output blocks, then never-hit blocks of short prompts,
then LRU over the rest with credit for blocks likely to be reused.

Short prompts are never shared in this traffic, while long prompts are.
A request's blocks turn idle tail first, so the first idle block of a
request tells us the prompt length. A request whose first computed block
is not at depth 0 began with a cache hit; the blocks it adds are reused
far more often than those of a prompt computed from scratch. A block whose
prefix was evicted and then recomputed (a ghost hit) has proven reusable."""
import math

from kvpolicy.policies._heap import HeapPolicy

SHORT_BLOCKS = 32       # prompts under 512 tokens
HIT_BONUS_MS = 20000.0  # extra idle-time credit per log2(hits+1)
EXT_MS = 20000.0        # credit for unhit blocks of a request that began with a hit
GHOST_MS = 40000.0      # credit for blocks recomputed after an eviction
MAX_REQS = 20000        # bound on per-request bookkeeping
MAX_GHOSTS = 60000      # bound on remembered evicted hashes


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.req_len = {}    # request -> prompt length in blocks
        self.req_ext = {}    # request -> began with a prefix hit
        self.ghosts = {}     # hash of an evicted long-prompt block
        self.reborn = set()  # ids of blocks recomputed after eviction
        self.n_reborn = self.n_keyed = 0

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        r = block.request
        length = self.req_len.get(r)
        if length is None:
            length = self.req_len[r] = block.depth + 1
            if len(self.req_len) > MAX_REQS:
                self.req_len.pop(next(iter(self.req_len)))
        h = block.hits
        if h == 0 and length < SHORT_BLOCKS:
            return (1, now)
        bonus = HIT_BONUS_MS * math.log2(h + 1)
        if h == 0 and self.req_ext.get(r):
            bonus += EXT_MS
        if block.id in self.reborn:
            bonus += GHOST_MS
            self.n_keyed += 1
        return (2, now + bonus)

    def on_cached(self, block, now):
        r = block.request
        if r not in self.req_ext:
            self.req_ext[r] = block.depth > 0
            if len(self.req_ext) > MAX_REQS:
                self.req_ext.pop(next(iter(self.req_ext)))
        if self.ghosts.pop(block.hash, None) is not None:
            self.reborn.add(block.id)
            self.n_reborn += 1

    def stats(self):
        return {"reborn": self.n_reborn, "ghosts": len(self.ghosts),
                "reborn_live": len(self.reborn), "keyed_reborn": self.n_keyed}

    def on_evicted(self, block, now):
        super().on_evicted(block, now)
        self.reborn.discard(block.id)
        if not block.is_output and self.req_len.get(block.request, SHORT_BLOCKS) >= SHORT_BLOCKS:
            self.ghosts[block.hash] = True
            if len(self.ghosts) > MAX_GHOSTS:
                self.ghosts.pop(next(iter(self.ghosts)))
