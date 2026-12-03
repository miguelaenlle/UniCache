"""First in, first out: evict the idle block that was computed earliest."""
from kvpolicy.policies._heap import HeapPolicy


class Policy(HeapPolicy):
    def key(self, block, now):
        return block.cached_at
