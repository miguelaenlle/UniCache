"""Three tiers, LRU within each.

1. Output blocks: never reused.
2. Prompt blocks that are rarely reused (measured on this workload with stats()):
   blocks of a session that has had a single request so far, if that request
   produced a long answer (>= 16 output blocks) or the block is deep (>= 64)
   with a non-trivial answer; and deep blocks of any long-answer request.
   Blocks already reused 3+ times (shared prefixes) are never in this tier.
3. Everything else.
"""
from kvpolicy.policies._heap import HeapPolicy

LONG_OUT = 20
DEEP = 64


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.sess_n = {}      # session -> requests seen
        self.olen = {}        # request -> output blocks
        self.tiers = [0, 0, 0]

    def _tier(self, block):
        if block.is_output:
            return 0
        if block.hits >= 3:
            return 2
        o = self.olen.get(block.request, 0)
        deep = block.depth >= DEEP
        single = self.sess_n.get(block.session, 1) < 2
        if single and (o >= LONG_OUT or (deep and o >= 2)):
            return 1
        if deep and o >= LONG_OUT:
            return 1
        return 2

    def key(self, block, now):
        t = self._tier(block)
        self.tiers[t] += 1
        return (t, now)

    def on_cached(self, block, now):
        r = block.request
        if r not in self.olen:
            self.olen[r] = 0
            s = block.session
            if s is not None:
                self.sess_n[s] = self.sess_n.get(s, 0) + 1
        if block.is_output:
            self.olen[r] += 1

    def stats(self):
        return {"idle_by_tier": self.tiers}
