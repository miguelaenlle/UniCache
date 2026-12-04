"""Eviction hook for real vLLM 0.33.0: the same `kvpolicy` policies as the simulator.

vLLM keeps evictable cached blocks at the tail of one free queue and takes new
blocks from the front, so the oldest idle block is evicted first (LRU). This
module wraps the block pool of a running scheduler, without changing vLLM's
source, so that a policy picks which idle cached blocks are taken instead:

  cache_full_blocks  -> policy.on_cached   (a block got a hash and is reusable)
  touch              -> policy.on_hit      (a request reused a block)
  free_blocks        -> policy.on_idle     (no request holds the block any more)
  get_new_blocks     -> policy.select_victims, for as many cached blocks as the
                        allocation would otherwise evict from the queue front
  eviction           -> policy.on_evicted

Eligibility stays with vLLM: a victim must be a cached block with no
references. Anything else the policy returns is ignored and vLLM's own order
fills in. Install with `install(scheduler, policy)` right after the scheduler
is built (gpu/steplog.py does this when KVSIM_POLICY_ARGS is set).
"""
from __future__ import annotations

import time

from kvpolicy.api import Block


class PoolHook:
    def __init__(self, scheduler, policy) -> None:
        self.policy = policy
        self.pool = pool = scheduler.kv_cache_manager.block_pool
        self.queue = pool.free_block_queue
        self.blocks: dict[int, Block] = {}
        self.t0 = time.perf_counter()
        self.select_calls = self.evictions = self.invalid = self.fallbacks = 0
        self.policy_seconds = 0.0

        self._cache_full_blocks = pool.cache_full_blocks
        self._touch = pool.touch
        self._free_blocks = pool.free_blocks
        self._get_new_blocks = pool.get_new_blocks
        self._maybe_evict = pool._maybe_evict_cached_block
        pool.cache_full_blocks = self.cache_full_blocks
        pool.touch = self.touch
        pool.free_blocks = self.free_blocks
        pool.get_new_blocks = self.get_new_blocks
        pool._maybe_evict_cached_block = self.maybe_evict

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    # -- a block becomes reusable --------------------------------------------
    def cache_full_blocks(self, request, blocks, num_cached_blocks, num_full_blocks, block_size,
                          kv_cache_group_id, block_mask=None):
        self._cache_full_blocks(request, blocks, num_cached_blocks, num_full_blocks, block_size,
                                kv_cache_group_id, block_mask)
        t0 = time.perf_counter()
        now = self.now()
        prompt_tokens = request.num_prompt_tokens
        for depth in range(num_cached_blocks, num_full_blocks):
            raw = blocks[depth]
            key = raw.block_hash
            if raw.is_null or key is None or raw.block_id in self.blocks:
                continue
            block = Block(raw.block_id, int.from_bytes(bytes(key)[:8], "little"), depth,
                          depth * block_size >= prompt_tokens, request.request_id, None, now)
            self.blocks[raw.block_id] = block
            self.policy.on_cached(block, now)
        self.policy_seconds += time.perf_counter() - t0

    # -- a request reuses blocks ---------------------------------------------
    def touch(self, blocks):
        idle = [raw.ref_cnt == 0 for raw in blocks]
        self._touch(blocks)
        t0 = time.perf_counter()
        now = self.now()
        for raw, was_idle in zip(blocks, idle):
            block = self.blocks.get(raw.block_id)
            if block is None or raw.is_null:
                continue
            block.idle = False
            block.hits += 1
            self.policy.on_hit(block, now, was_idle)
        self.policy_seconds += time.perf_counter() - t0

    # -- requests let go of blocks -------------------------------------------
    def free_blocks(self, ordered_blocks):
        ordered = list(ordered_blocks)
        self._free_blocks(ordered)
        t0 = time.perf_counter()
        now = self.now()
        for raw in ordered:  # already in eviction order: a request's tail first
            if raw.is_null or raw.ref_cnt != 0 or raw.block_hash is None:
                continue
            block = self.blocks.get(raw.block_id)
            if block is None or block.idle:
                continue
            block.idle = True
            block.idle_since = now
            block.stamp += 1
            self.policy.on_idle(block, now)
        self.policy_seconds += time.perf_counter() - t0

    # -- the cache needs room -------------------------------------------------
    def get_new_blocks(self, num_blocks):
        # Count the cached blocks vLLM would evict: those among the first
        # `num_blocks` of the free queue (uncached free blocks sit in front).
        needed = 0
        raw = self.queue.fake_free_list_head.next_free_block
        for _ in range(min(num_blocks, self.queue.num_free_blocks)):
            if raw.block_hash is not None:
                needed += 1
            raw = raw.next_free_block
        if needed:
            t0 = time.perf_counter()
            self.select_calls += 1
            chosen, seen = [], set()
            for bid in self.policy.select_victims(needed, self.now()):
                raw = self.pool.blocks[bid] if 0 <= bid < len(self.pool.blocks) else None
                if (raw is None or raw.ref_cnt != 0 or raw.block_hash is None or bid in seen
                        or len(chosen) >= needed):
                    self.invalid += 1
                    continue
                seen.add(bid)
                chosen.append(raw)
            self.fallbacks += needed - len(chosen)
            self.policy_seconds += time.perf_counter() - t0
            # Move the chosen blocks to the front so the allocation takes them.
            for raw in chosen:
                self.queue.remove(raw)
            if chosen:
                self.queue.prepend_n(chosen)
        return self._get_new_blocks(num_blocks)

    def maybe_evict(self, raw):
        evicted = self._maybe_evict(raw)
        if evicted:
            self.evictions += 1
            block = self.blocks.pop(raw.block_id, None)
            if block is not None:
                self.policy.on_evicted(block, self.now())
        return evicted

    def stats(self) -> dict:
        return {"select_calls": self.select_calls, "evictions": self.evictions,
                "invalid_victims": self.invalid, "lru_fallbacks": self.fallbacks,
                "policy_seconds": round(self.policy_seconds, 4), "policy": self.policy.stats()}


def install(scheduler, args: dict) -> PoolHook:
    """args: {"policy": name or path, "params": {...}} as for the simulator."""
    from kvpolicy.entry import load_policy_class

    cls = load_policy_class(args["policy"])
    pool = scheduler.kv_cache_manager.block_pool
    policy = cls(len(pool.blocks), scheduler.block_size, **args.get("params", {}))
    return PoolHook(scheduler, policy)
