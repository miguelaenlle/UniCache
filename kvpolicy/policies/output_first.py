"""Evict generated-token blocks before any prompt block; otherwise LRU.

In these replays the next turn's prompt never matches what the engine
generated, so output blocks are never reused."""
from kvpolicy.policies._heap import HeapPolicy


class Policy(HeapPolicy):
    def key(self, block, now):
        return 0 if block.is_output else 1
