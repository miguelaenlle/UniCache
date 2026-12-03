"""Least frequently used: evict the idle block with the fewest hits so far;
ties go to the one idle longest."""
from kvpolicy.policies._heap import HeapPolicy


class Policy(HeapPolicy):
    def key(self, block, now):
        return block.hits
