"""Evict blocks that will almost never be reused first (generated tokens, and
the last block of each prompt), then prompt blocks by idle time plus bonuses
for past hits, short prompts and multi-request sessions."""
from kvpolicy.policies._heap import HeapPolicy

HIT_BONUS = (0.0, 10000.0, 20000.0, 30000.0)  # ms of extra life by past hits
SESSION_BONUS = 0.0    # ms of extra life for multi-request sessions
SHORT = 32             # prompts under this many blocks count as short
SHORT_BONUS = 40000.0 # ms of extra life for blocks of short prompts


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.sess_reqs = {}  # session -> requests seen (capped at 2)
        self.span = {}       # request -> [first, last] prompt depth it computed
        self.tail_seen = set()  # requests whose tail block has turned idle

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        req = block.request
        sp = self.span.get(req)
        if sp is None:
            return (1, now + HIT_BONUS[min(block.hits, 3)])
        if req not in self.tail_seen:
            self.tail_seen.add(req)
            if sp[1] == block.depth:
                if sp[0] == sp[1]:
                    del self.span[req]
                    self.tail_seen.discard(req)
                return (0, now)  # tail of a prompt: almost never reused
        k = now + HIT_BONUS[min(block.hits, 3)]
        if sp[1] < SHORT:
            k += SHORT_BONUS
        r = self.sess_reqs.get(block.session)
        if r is not None and len(r) > 1:
            k += SESSION_BONUS
        if block.depth <= sp[0]:  # head of what it computed: done with it
            del self.span[req]
            self.tail_seen.discard(req)
        return (1, k)

    def on_cached(self, block, now):
        if block.is_output:
            return
        s = block.session
        if s is not None:
            r = self.sess_reqs.setdefault(s, set())
            if len(r) < 2:
                r.add(block.request)
        sp = self.span.get(block.request)
        if sp is None:
            self.span[block.request] = [block.depth, block.depth]
        elif block.depth > sp[1]:
            sp[1] = block.depth
