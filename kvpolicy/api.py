"""The eviction-policy interface shared by the simulator and (later) real vLLM.

A policy sees what happens to cached KV blocks and, when the cache needs room,
names which evictable blocks to drop. It never sees future requests.

Life of a block:
  on_cached   the block was computed and can now be reused by other requests
              (the request that computed it still holds it)
  on_idle     no request holds it any more: it is evictable
  on_hit      a request reused it; `was_idle` says whether that took it out of
              the evictable set
  on_evicted  it left the cache
"""
from __future__ import annotations


class Block:
    __slots__ = (
        "id", "hash", "depth", "is_output", "request", "session",
        "cached_at", "idle", "idle_since", "hits", "stamp",
    )

    def __init__(self, id, hash, depth, is_output, request, session, cached_at):
        self.id = id                  # opaque handle; return it to evict the block
        self.hash = hash              # identity of the whole prefix up to this block
        self.depth = depth            # block index in its sequence
        self.is_output = is_output    # holds generated tokens, not prompt
        self.request = request        # request that computed it
        self.session = session        # that request's session, or None
        self.cached_at = cached_at    # engine clock, ms
        self.idle = False
        self.idle_since = None
        self.hits = 0
        self.stamp = 0                # bumped every time the block turns idle


class Policy:
    """Base class. Override what you need; `select_victims` is required."""

    def __init__(self, capacity_blocks: int, block_size: int, **params):
        self.capacity_blocks = capacity_blocks
        self.block_size = block_size

    def on_cached(self, block: Block, now: float) -> None:
        pass

    def on_idle(self, block: Block, now: float) -> None:
        pass

    def on_hit(self, block: Block, now: float, was_idle: bool) -> None:
        pass

    def on_evicted(self, block: Block, now: float) -> None:
        pass

    def select_victims(self, n: int, now: float) -> list[int]:
        """Return up to n distinct ids of idle blocks. Do not remove them from
        your own state here: `on_evicted` is called for each one."""
        raise NotImplementedError

    def stats(self) -> dict:
        return {}
