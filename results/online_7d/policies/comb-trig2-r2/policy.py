"""Joint policy: eviction ranks idle blocks (generated-token blocks first, then
never-hit prompt blocks, then hit prompt blocks; least recently idle first,
deeper blocks first on ties); admission favours short uncached prompts, with aging."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE_CAP = 5000.0  # ms; older requests go first, oldest first
    AGE_RATE = 0.5    # tokens of priority gained per ms waited

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry

    def on_idle(self, block, now):
        self.idle[block.id] = block.stamp
        tier = 0 if block.is_output else (2 if block.hits else 1)
        heapq.heappush(self.heap, ((tier, now), block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        old, rest = [], []
        for i, w in enumerate(waiting):
            age = now - w.first_seen
            if age > self.AGE_CAP:
                old.append((w.first_seen, i))
            else:
                left = w.prompt_tokens - w.computed_tokens
                rest.append((max(left, 0) - self.AGE_RATE * age, i))
        old.sort()
        rest.sort()
        return [i for _, i in old] + [i for _, i in rest]
