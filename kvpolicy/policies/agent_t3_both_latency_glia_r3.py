"""Joint policy.

Eviction: generated-token blocks go first (never reused), then prompt blocks
least recently used first.

Admission: shortest predicted job first. A request's job size is the output
length of its session's most recent request (no history: the global mean)."""
from collections import OrderedDict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = OrderedDict()  # idle output blocks, oldest first
        self.idle_prompt = OrderedDict()  # idle prompt blocks, oldest first
        self.sess_out = {}             # session -> (latest request, its output blocks)
        self.out_sum = 0               # output blocks seen in total
        self.out_n = 0                 # requests that generated at least one block

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is None or not block.is_output:
            return
        req, cnt = self.sess_out.get(block.session, (None, 0))
        if req != block.request:
            req, cnt = block.request, 0
            self.out_n += 1
        self.sess_out[block.session] = (req, cnt + 1)
        self.out_sum += 1

    def on_idle(self, block, now):
        (self.idle_out if block.is_output else self.idle_prompt)[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle_prompt.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle_prompt.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for idle in (self.idle_out, self.idle_prompt):
            for bid in idle:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        mean = self.out_sum / self.out_n if self.out_n else 14.0
        sess_out = self.sess_out
        keys = []
        for i, w in enumerate(waiting):
            last = sess_out.get(w.session)
            keys.append((mean if last is None else last[1], i))
        keys.sort()
        return [i for _, i in keys]
