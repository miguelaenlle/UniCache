"""Output blocks first; prompt blocks by recency plus a bonus for past reuse.

Generated-token blocks are never reused (follow-up prompts do not contain the
generated text), so they always go first. Prompt blocks are ordered by the time
they turned idle, shifted later by A ms per doubling of the number of times
their prefix has been requested. The count is kept per prefix hash in a bounded
history that survives eviction, so a prefix that was evicted and recomputed by
another request keeps the credit it earned in earlier lifetimes.

A block's prefix is requested at least as often as any block extending it, and
a request's blocks turn idle tail first, so a parent never ranks below its
children: evictions stay at the tails of prefixes and leave no orphans."""
import math

from kvpolicy.policies._heap import HeapPolicy


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.A = float(params.get("A", 20000.0))  # ms of credit per doubling of reuse
        self.hist_cap = 8 * capacity_blocks
        self.uses = {}            # prefix hash -> times requested (bounded, oldest first)
        self.recomputed = 0

    def touch(self, h):
        uses = self.uses
        u = uses.pop(h, 0) + 1
        uses[h] = u               # move to the newest end
        if len(uses) > self.hist_cap:
            del uses[next(iter(uses))]
        return u

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        return (1, now + self.A * math.log2(self.uses.get(block.hash, 1)))

    def on_cached(self, block, now):
        if not block.is_output and self.touch(block.hash) > 1:
            self.recomputed += 1

    def on_hit(self, block, now, was_idle):
        super().on_hit(block, now, was_idle)
        if not block.is_output:
            self.touch(block.hash)

    def stats(self):
        return {"recomputed_seen_blocks": self.recomputed, "history": len(self.uses)}
