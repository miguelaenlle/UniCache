"""Bridge between the simulator's eviction hook and a `Policy` object.

The fork loads this file (env KVSIM_POLICY) and calls `make_hook(args)`:

  args = {"policy": "lru" | "/path/to/policy.py",   # built-in name or a file defining `Policy`
          "capacity_blocks": int, "block_size": int,
          "params": {...},                          # passed to the policy
          "record": "/path/uses.pkl"}               # optional: record block uses (for OPT)
"""
from __future__ import annotations

import importlib
import importlib.util
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from kvpolicy.api import Block  # noqa: E402

EV_CACHED, EV_IDLE, EV_BUSY, EV_EVICTED, EV_HIT = 0, 1, 2, 3, 4


def load_policy_class(name: str):
    if name.endswith(".py"):
        spec = importlib.util.spec_from_file_location("kvsim_user_policy", name)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    else:
        module = importlib.import_module(f"kvpolicy.policies.{name}")
    return module.Policy


class Hook:
    def __init__(self, policy, record=None):
        self.policy = policy
        self.blocks: dict[int, Block] = {}
        self.record = record
        self.uses: dict[int, list[float]] = {}   # prompt-block hash -> times it was needed
        self.resident: dict[int, int] = {}       # prompt-block hash -> cached copies now
        self.ever_cached: set[int] = set()
        self.prompt_blocks_computed = 0
        self.prompt_blocks_recomputed = 0        # computed again after its last copy was evicted
        self.prompt_block_hits = 0
        self.evicted = 0

    def _use(self, block: Block, t: float) -> None:
        if self.record is not None and not block.is_output:
            self.uses.setdefault(block.hash, []).append(t)

    def __call__(self, events, n, now):
        policy, blocks = self.policy, self.blocks
        for kind, bid, t, h, depth, is_output, request, session in events:
            if kind == EV_CACHED:
                block = Block(bid, h, depth, is_output, request, session, t)
                blocks[bid] = block
                if not is_output:
                    self.prompt_blocks_computed += 1
                    if h in self.ever_cached and not self.resident.get(h):
                        self.prompt_blocks_recomputed += 1
                    self.ever_cached.add(h)
                    self.resident[h] = self.resident.get(h, 0) + 1
                    self._use(block, t)
                policy.on_cached(block, t)
                continue
            block = blocks.get(bid)
            if block is None:
                continue
            if kind == EV_IDLE:
                block.idle = True
                block.idle_since = t
                block.stamp += 1
                policy.on_idle(block, t)
            elif kind == EV_BUSY or kind == EV_HIT:
                was_idle = block.idle
                block.idle = False
                block.hits += 1
                if not block.is_output:
                    self.prompt_block_hits += 1
                    self._use(block, t)
                policy.on_hit(block, t, was_idle)
            else:
                self._evict(bid, t)
        if n == 0:
            return []
        victims = list(policy.select_victims(n, now))
        for bid in victims:
            self._evict(bid, now)
        return victims

    def _evict(self, bid, t):
        block = self.blocks.pop(bid, None)
        if block is None:
            return
        self.evicted += 1
        if not block.is_output:
            self.resident[block.hash] -= 1
        self.policy.on_evicted(block, t)

    def finish(self):
        if self.record is not None:
            with open(self.record, "wb") as f:
                pickle.dump(self.uses, f, protocol=pickle.HIGHEST_PROTOCOL)
        return {
            "prompt_blocks_computed": self.prompt_blocks_computed,
            "prompt_blocks_recomputed_after_eviction": self.prompt_blocks_recomputed,
            "prompt_block_hits": self.prompt_block_hits,
            "blocks_evicted": self.evicted,
            "policy": self.policy.stats(),
        }


def make_hook(args):
    cls = load_policy_class(args["policy"])
    policy = cls(int(args["capacity_blocks"]), int(args.get("block_size", 16)), **args.get("params", {}))
    return Hook(policy, record=args.get("record"))
