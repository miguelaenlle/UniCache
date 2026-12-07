"""Joint policy: tiered LRU eviction; admission shortest prompt first, with aging
so old requests go first."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_RATE = 0.25   # tokens of priority credit per ms waited
NT = 4            # eviction tiers (see Policy.__init__)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        # idle blocks by tier, each oldest first; evicted from tier 0 up:
        # 0 output, 1 never-hit prompt of a session on its 1st request,
        # 2 never-hit prompt of a session on its 2nd+ request,
        # 3 prompt blocks hit at least once
        self.tiers = [{} for _ in range(NT)]
        self.tier_of = {}      # idle block id -> tier
        self.sess_last = {}    # session -> last request seen
        self.sess_turns = {}   # session -> requests seen

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if not block.is_output and s is not None and self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            t = 0
        elif block.hits:
            t = NT - 1
        elif self.sess_turns.get(block.session, 1) > 1:
            t = 2
        else:
            t = 1
        self.tiers[t][block.id] = None
        self.tier_of[block.id] = t

    def on_hit(self, block, now, was_idle):
        t = self.tier_of.pop(block.id, None)
        if t is not None:
            del self.tiers[t][block.id]

    def on_evicted(self, block, now):
        t = self.tier_of.pop(block.id, None)
        if t is not None:
            del self.tiers[t][block.id]

    def select_victims(self, n, now):
        v = []
        for d in self.tiers:
            v.extend(islice(d, n - len(v)))
            if len(v) >= n:
                break
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        aged, rest = [], []
        for i, w in enumerate(waiting):
            if w.preempted:
                aged.append(i)
            else:
                rest.append((w.prompt_tokens - AGE_RATE * (now - w.first_seen), i))
        rest.sort()
        return aged + [i for _, i in rest]
