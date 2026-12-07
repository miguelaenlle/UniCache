"""Eviction: output blocks first (never reused), then least recently used
prompt blocks, where blocks of sessions seen only once look older (two thirds
of sessions never send a second request).
Admission: shortest uncached prompt first, with aging and a hard guard for the tail.

A request's uncached prompt is estimated from its session's cached prompt
blocks, which approximate its cached prefix."""
from itertools import islice

from kvpolicy.api import Policy as Base

PREFILL_MS = 0.15        # assumed ms per uncached prompt token
AGE_MS = 9000.0          # requests waiting longer than this go first, oldest first
AGING = 0.06            # ms of cost forgiven per ms waited
SINGLE_PENALTY = 90000.0  # ms older a once-seen session's unshared blocks look


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}     # idle output blocks
        self.idle_one = {}     # idle unshared prompt blocks of sessions seen once
        self.idle = {}         # other idle prompt blocks; id -> idle since, oldest first
        self.sess_blocks = {}  # session -> prompt blocks in the cache
        self.sess_req = {}     # session -> last request that cached a prompt block
        self.sess_turns = {}   # session -> requests seen

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1
        if self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = now
        elif block.hits == 0 and self.sess_turns.get(block.session, 1) == 1:
            self.idle_one[block.id] = now
        else:
            self.idle[block.id] = now

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_one.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_one.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            self.sess_blocks[s] -= 1

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        want = n - len(v)
        one, many = self.idle_one, self.idle
        while want and one and many:
            b1 = next(iter(one))
            b2 = next(iter(many))
            if one[b1] - SINGLE_PENALTY <= many[b2]:
                del one[b1]
                v.append(b1)
            else:
                del many[b2]
                v.append(b2)
            want -= 1
        if want:
            v.extend(islice(one or many, want))
        return v

    def stats(self):
        h = {}
        for t in self.sess_turns.values():
            k = t if t <= 6 else (10 if t <= 10 else (20 if t <= 20 else 99))
            h[k] = h.get(k, 0) + 1
        return {"turns_hist": dict(sorted(h.items()))}

    # ---- queue ----
    def order(self, waiting, running, now):
        if len(waiting) < 2:
            return list(range(len(waiting)))
        old, rest = [], []
        bs, sb = self.block_size, self.sess_blocks
        for i, w in enumerate(waiting):
            if w.preempted or now - w.first_seen > AGE_MS:
                old.append((w.first_seen, i))
                continue
            s = w.session
            unc = w.prompt_tokens - (sb.get(s, 0) * bs if s is not None else 0)
            if unc < 0:
                unc = 0
            rest.append((unc * PREFILL_MS - AGING * (now - w.first_seen), i))
        old.sort()
        rest.sort()
        return [i for _, i in old] + [i for _, i in rest]
