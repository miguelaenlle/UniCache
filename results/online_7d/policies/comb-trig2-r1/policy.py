"""Segmented eviction (output -> probation -> protected); shortest-prompt-first admission with an age cap."""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_CAP_MS = 8000.0  # requests waiting longer than this go first, oldest first
HOT_HITS = 2  # protected blocks reused this often get one second chance before eviction


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle generated-token blocks: never reused
        self.idle = {}       # probation: idle prompt blocks, oldest idle first
        self.protected = {}  # idle prompt blocks already reused, or of multi-request sessions
        self.sess_req = {}   # session -> first request seen
        self.multi = set()   # sessions seen with two or more requests

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and s not in self.multi:
            if self.sess_req.setdefault(s, block.request) != block.request:
                self.multi.add(s)

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif block.hits > 0 or block.session in self.multi:
            self.protected[block.id] = block.hits >= HOT_HITS  # True: one second chance
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.protected.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.protected.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        if len(v) < n:
            p, spared = self.protected, []
            for bid, chance in p.items():
                if chance:  # often-shared block at the LRU end: spared once
                    spared.append(bid)
                else:
                    v.append(bid)
                    if len(v) == n:
                        break
            for bid in spared:  # back of the queue, chance used up
                del p[bid]
                p[bid] = False
            if len(v) < n:  # everything left had a chance; now take it in LRU order
                sv = set(v)
                v.extend(islice((b for b in p if b not in sv), n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        old, young = [], []
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > AGE_CAP_MS:
                old.append(i)
            else:
                young.append(i)
        young.sort(key=lambda i: waiting[i].prompt_tokens)
        return old + young

    def stats(self):
        return {"protected_idle": len(self.protected), "probation_idle": len(self.idle)}
