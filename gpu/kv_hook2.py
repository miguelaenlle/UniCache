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

Block ids. vLLM's block ids are pool slots and are reused after an eviction; the
simulator gives every cached block an id that is never reused, and policies key
their state by id. This module therefore numbers blocks itself (`Block.id` is a
counter) and maps a victim's id back to its slot. gpu/kv_hook.py is the first
version, which passed the slot number through: there a policy's stale entries
for an evicted block matched whatever block took the slot next (job 3722403:
25,214 prefix chains broken on the GPU against 5 in the simulator).

Eligibility stays with vLLM: a victim must be a cached block with no
references. Anything else the policy returns is ignored and vLLM's own order
fills in. Install with `install(scheduler, policy)` right after the scheduler
is built (gpu/steplog.py does this when KVSIM_POLICY_ARGS is set).
"""
from __future__ import annotations

import os
import time

from kvpolicy.api import Block


class PoolHook:
    def __init__(self, scheduler, policy) -> None:
        self.policy = policy
        self.pool = pool = scheduler.kv_cache_manager.block_pool
        self.queue = pool.free_block_queue
        self.blocks: dict[int, Block] = {}     # pool slot -> the block cached there now
        self.slot_of: dict[int, int] = {}      # Block.id -> pool slot
        self.next_id = 1
        self.resets = 0
        self.t0 = time.perf_counter()
        self.select_calls = self.evictions = self.invalid = self.fallbacks = 0
        self.seen_requests: dict[str, bool] = {}  # request id -> did it carry a session
        self.policy_seconds = 0.0
        # Optional event log (env KVSIM_EVENT_LOG=path), same columns as the simulator's
        # (kvpolicy/entry.py), to compare what a policy is told on the two sides:
        #   kind  ms  block  hash  depth  is_output  request  session  extra
        #   kind: C cached, H hit (extra: 1 if the block was idle), I idle, E evicted,
        #         S select_victims (block = how many were asked for, extra = how many valid)
        self.events = None
        if os.environ.get("KVSIM_EVENT_LOG"):
            self.events = open(os.environ["KVSIM_EVENT_LOG"], "w", buffering=1 << 20)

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
        self._reset_prefix_cache = pool.reset_prefix_cache
        pool.reset_prefix_cache = self.reset_prefix_cache

    def now(self) -> float:
        return (time.perf_counter() - self.t0) * 1000.0

    def _log(self, kind, block, now, extra="") -> None:
        self.events.write(f"{kind}\t{now:.1f}\t{block.id}\t{block.hash}\t{block.depth}\t{int(block.is_output)}"
                          f"\t{block.request}\t{block.session}\t{extra}\n")

    # -- a block becomes reusable --------------------------------------------
    def cache_full_blocks(self, request, blocks, num_cached_blocks, num_full_blocks, block_size,
                          kv_cache_group_id, block_mask=None):
        self._cache_full_blocks(request, blocks, num_cached_blocks, num_full_blocks, block_size,
                                kv_cache_group_id, block_mask)
        t0 = time.perf_counter()
        now = self.now()
        prompt_tokens = request.num_prompt_tokens
        session = session_of(request.request_id) or getattr(request, "session_id", None)
        if request.request_id not in self.seen_requests:
            self.seen_requests[request.request_id] = session is not None
        for depth in range(num_cached_blocks, num_full_blocks):
            raw = blocks[depth]
            key = raw.block_hash
            if raw.is_null or key is None:
                continue
            h = int.from_bytes(bytes(key)[:8], "little")
            known = self.blocks.get(raw.block_id)
            if known is not None:
                if known.hash == h:
                    continue
                self._forget(raw.block_id, now)  # the slot was recycled without an eviction we saw
            block = Block(self.next_id, h, depth,
                          depth * block_size >= prompt_tokens, request.request_id, session, now)
            self.next_id += 1
            self.blocks[raw.block_id] = block
            self.slot_of[block.id] = raw.block_id
            if self.events:
                self._log("C", block, now)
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
            if self.events:
                self._log("H", block, now, int(was_idle))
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
            if self.events:
                self._log("I", block, now)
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
                slot = self.slot_of.get(bid)
                raw = self.pool.blocks[slot] if slot is not None else None
                if (raw is None or raw.ref_cnt != 0 or raw.block_hash is None or bid in seen
                        or len(chosen) >= needed):
                    self.invalid += 1
                    continue
                seen.add(bid)
                chosen.append(raw)
            self.fallbacks += needed - len(chosen)
            if self.events:
                self.events.write(f"S\t{self.now():.1f}\t{needed}\t0\t0\t0\t\t\t{len(chosen)}\n")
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
            self._forget(raw.block_id, self.now())
        return evicted

    def _forget(self, slot, now) -> None:
        block = self.blocks.pop(slot, None)
        if block is not None:
            del self.slot_of[block.id]
            if self.events:
                self._log("E", block, now)
            self.policy.on_evicted(block, now)

    def reset_prefix_cache(self):
        """vLLM drops every cached block at once (the replay does this after warm-up)."""
        done = self._reset_prefix_cache()
        if done:
            self.resets += 1
            now = self.now()
            for slot in list(self.blocks):
                self._forget(slot, now)
        return done

    def _policy_stats(self) -> dict:
        """The policy's own counters. An error in them must never stop the server (job 3734262, run 3: a policy
        divided by a count that was still zero when the stats were first written, and the engine died)."""
        try:
            return self.policy.stats()
        except Exception as e:
            return {"stats_error": repr(e)}

    def stats(self) -> dict:
        if self.events:
            self.events.flush()
        return {"select_calls": self.select_calls, "evictions": self.evictions,
                "invalid_victims": self.invalid, "lru_fallbacks": self.fallbacks,
                "policy_seconds": round(self.policy_seconds, 4), "policy": self._policy_stats(),
                "hook": "kv_hook2", "prefix_cache_resets": self.resets, "blocks_numbered": self.next_id - 1,
                "requests_seen": len(self.seen_requests),
                "requests_with_session": sum(self.seen_requests.values()),
                "sample_request_ids": list(self.seen_requests)[-3:]}


def session_of(request_id: str):
    """The replay client sends `X-Request-Id: <session>~<turn>~<nonce>` and vLLM wraps it
    (for example `cmpl-<header>-0`); recover the session, or None for other requests."""
    if "~" not in request_id:
        return None
    head = request_id.split("~", 1)[0]
    for prefix in ("cmpl-", "chatcmpl-"):
        if head.startswith(prefix):
            head = head[len(prefix):]
    return head or None


def install(scheduler, args: dict) -> PoolHook:
    """args: {"policy": name or path, "params": {...}} as for the simulator."""
    from kvpolicy.entry import load_policy_class

    cls = load_policy_class(args["policy"])
    pool = scheduler.kv_cache_manager.block_pool
    policy = cls(len(pool.blocks), scheduler.block_size, **args.get("params", {}))
    return PoolHook(scheduler, policy)
