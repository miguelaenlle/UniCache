"""LRU, with blocks of large sessions aged faster than those of small ones.

A cached prefix saves its request's prefill; a small session needs few blocks
to get a full hit, so per block of cache it buys more on-time requests.
"""
from kvpolicy.policies._heap import HeapPolicy

ALPHA = 3.0  # ms of extra age per block of the owning session's longest prompt


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.sess_depth = {}

    def on_cached(self, block, now):
        s = block.session
        if block.depth > self.sess_depth.get(s, -1):
            self.sess_depth[s] = block.depth

    def key(self, block, now):
        if block.is_output:
            return now - 1e9  # generated tokens are never reused
        return now - ALPHA * self.sess_depth.get(block.session, block.depth)
