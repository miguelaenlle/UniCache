"""Output blocks first; prompt blocks by idle time plus a credit per past hit.

Never-hit prompt blocks are penalised when they are the last block of their
prompt (almost never reused) or belong to a request that matched only the
first cached block (reused about half as often as the rest).
"""
from kvpolicy.policies._heap import HeapPolicy

HIT_CREDIT_MS = 50000.0
MAX_HITS = 4
TAIL_PENALTY_MS = 60000.0
SHALLOW_MATCH_PENALTY_MS = 20000.0


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.req_span = {}   # request -> [first, last] prompt depth it computed

    def on_cached(self, block, now):
        if block.is_output:
            return
        span = self.req_span.get(block.request)
        if span is None:
            self.req_span[block.request] = [block.depth, block.depth]
        elif block.depth > span[1]:
            span[1] = block.depth

    def on_evicted(self, block, now):
        super().on_evicted(block, now)
        if not block.is_output:
            span = self.req_span.get(block.request)
            if span is not None and block.depth == span[0]:
                del self.req_span[block.request]

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        k = now + HIT_CREDIT_MS * min(block.hits, MAX_HITS)
        if block.hits == 0:
            span = self.req_span.get(block.request)
            if span is not None:
                if block.depth == span[1]:
                    k -= TAIL_PENALTY_MS
                if span[0] <= 1:
                    k -= SHALLOW_MATCH_PENALTY_MS
        return (1, k)
