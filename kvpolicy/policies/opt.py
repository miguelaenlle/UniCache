"""Belady-style bound: evict the idle block whose next use is farthest away.

The future comes from a reference replay of the same trace (`uses`: prompt
prefix hash -> the times a request needed it). The k-th use of a hash in this
run is matched to the k-th use in the reference. This is a privileged baseline
for measuring headroom, never something an agent may see. It maximizes hits
given the reference's order; it is not optimal for latency.
"""
import pickle

from kvpolicy.policies._heap import HeapPolicy

INF = float("inf")


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, uses=None, **params):
        super().__init__(capacity_blocks, block_size)
        with open(uses, "rb") as f:
            self.uses = pickle.load(f)
        self.seen = {}  # hash -> uses observed so far in this run

    def on_cached(self, block, now):
        if not block.is_output:
            self.seen[block.hash] = self.seen.get(block.hash, 0) + 1

    def on_hit(self, block, now, was_idle):
        super().on_hit(block, now, was_idle)
        if not block.is_output:
            self.seen[block.hash] = self.seen.get(block.hash, 0) + 1

    def key(self, block, now):
        if block.is_output:
            return -INF  # never reused in these replays
        times = self.uses.get(block.hash)
        k = self.seen.get(block.hash, 0)
        nxt = times[k] if times is not None and k < len(times) else INF
        return -nxt
