# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: LRU (tail-first ties) + protection of blocks demanded by
# admitted-but-not-yet-scheduled requests. No simulator imports.
import heapq, math
from collections import defaultdict

BASELINE = 'LRU'

# Tunables
FREQ_ALPHA = 0.5    # recency credit per log2(1+reuse count), in units of mean victim age


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 16)
        self.now = 0.0
        self.age_ema = 1.0
        self._reset_cache_state()
        # online request history survives cache resets
        self.demand = defaultdict(int)      # content_hash -> #pending requests needing it
        self.req_hashes = {}                # request_id -> list of hashes still counted
        self.hash_hits = defaultdict(int)   # content_hash -> reuse count (ghost-friendly)

    def _reset_cache_state(self):
        self.blocks = {}                    # block_id -> state dict
        self.eligible = {}                  # block_id -> version
        self.by_hash = defaultdict(set)     # content_hash -> eligible block ids
        self.heap_n = []                    # normal candidates
        self.heap_p = []                    # protected candidates
        self.steps = {}
        self.ver = 0

    # ---------------------------------------------------------------- helpers
    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = {'gen': 0, 'hash': None, 'depth': 0, 'last': -1.0}
            self.blocks[block_id] = b
        return b

    def _key(self, b):
        h = b['hash']
        c = self.hash_hits.get(h, 0) if h is not None else 0
        score = b['last']
        if FREQ_ALPHA and c:
            score += FREQ_ALPHA * self.age_ema * math.log2(1 + c)
        return (score, -b['depth'])

    def _push(self, block_id):
        b = self.blocks[block_id]
        self.ver += 1
        v = self.ver
        self.eligible[block_id] = v
        k = self._key(b)
        if b['hash'] is not None and self.demand.get(b['hash'], 0) > 0:
            heapq.heappush(self.heap_p, (k, v, block_id))
        else:
            heapq.heappush(self.heap_n, (k, v, block_id))
        self._maybe_compact()

    def _maybe_compact(self):
        n = len(self.eligible)
        if len(self.heap_n) + len(self.heap_p) > 4 * n + 1000:
            hn, hp = [], []
            for bid, v in self.eligible.items():
                b = self.blocks[bid]
                k = self._key(b)
                if b['hash'] is not None and self.demand.get(b['hash'], 0) > 0:
                    hp.append((k, v, bid))
                else:
                    hn.append((k, v, bid))
            heapq.heapify(hn)
            heapq.heapify(hp)
            self.heap_n, self.heap_p = hn, hp

    def _make_ineligible(self, block_id):
        if block_id in self.eligible:
            del self.eligible[block_id]
            b = self.blocks.get(block_id)
            if b is not None and b['hash'] is not None:
                s = self.by_hash.get(b['hash'])
                if s is not None:
                    s.discard(block_id)
                    if not s:
                        del self.by_hash[b['hash']]

    def _rehash_class(self, h):
        for bid in list(self.by_hash.get(h, ())):
            if bid in self.eligible:
                self._push(bid)

    def _add_demand(self, rid, hashes):
        hs = [str(h) for h in hashes or ()]
        if rid in self.req_hashes:
            return
        self.req_hashes[rid] = hs
        for h in hs:
            self.demand[h] += 1
            if self.demand[h] == 1 and h in self.by_hash:
                self._rehash_class(h)

    def _drop_demand(self, rid):
        hs = self.req_hashes.pop(rid, None)
        if not hs:
            return
        for h in hs:
            c = self.demand.get(h, 0) - 1
            if c <= 0:
                self.demand.pop(h, None)
                if h in self.by_hash:
                    self._rehash_class(h)
            else:
                self.demand[h] = c

    # ---------------------------------------------------------------- events
    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self._reset_cache_state()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            self._make_ineligible(block_id)
            b['gen'] = event.get('generation', b['gen'] + 1)
            b['last'] = -1.0
            if kind == 'block_allocated':
                b['hash'] = None
                b['depth'] = 0
        elif kind == 'hash_binding':
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b['hash'] = str(event['content_hash'])
            b['depth'] = event.get('depth', b['depth'])
        elif kind == 'block_activated':
            h = event.get('content_hash')
            if h is not None:
                self.hash_hits[str(h)] += 1
            if event.get('refcount', 1) == 1:
                self._make_ineligible(block_id)
                self._block(block_id)['last'] = -1.0
        elif kind == 'eligibility_changed':
            b = self._block(block_id)
            if event.get('eligible', True):
                self._make_ineligible(block_id)
                if event.get('content_hash') is not None:
                    b['hash'] = str(event['content_hash'])
                b['depth'] = event.get('depth', b['depth'])
                b['gen'] = event.get('generation', b['gen'])
                if b['last'] < 0:
                    b['last'] = self.now
                if b['hash'] is not None:
                    self.by_hash[b['hash']].add(block_id)
                self._push(block_id)
            else:
                self._make_ineligible(block_id)
                b['last'] = -1.0
        elif kind == 'sequence_step':
            sid = event.get('sequence_id')
            self.steps[sid] = event
            rid = event.get('request_id')
            if rid is not None and rid in self.req_hashes:
                self._drop_demand(rid)
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            t = self.now
            if step:
                t = step.get('now', step.get('time', self.now))
            for bid in event.get('block_ids') or ():
                b = self._block(bid)
                b['last'] = t
                if bid in self.eligible:
                    self._push(bid)
            self.steps.pop(sid, None)
        elif kind == 'request_admitted':
            rid = event.get('request_id')
            if rid is not None:
                self._add_demand(rid, event.get('prefix_hashes'))
        elif kind == 'request_finished':
            self._drop_demand(event.get('request_id'))
        elif kind == 'block_evicted':
            self._make_ineligible(block_id)

    def _pop(self, heap):
        while heap:
            k, v, bid = heapq.heappop(heap)
            if self.eligible.get(bid) == v:
                return bid
        return None

    def evict(self, context):
        self.now = context.get('now', self.now)
        bid = self._pop(self.heap_n)
        if bid is None:
            bid = self._pop(self.heap_p)
        if bid is None:
            # should not happen; rebuild and retry
            self.heap_n, self.heap_p = [], []
            for b2, v in list(self.eligible.items()):
                heapq.heappush(self.heap_n, (self._key(self.blocks[b2]), v, b2))
            bid = self._pop(self.heap_n)
        age = self.now - self.blocks[bid]['last']
        if age >= 0:
            self.age_ema += 0.001 * (age - self.age_ema)
        self._make_ineligible(bid)
        return {'block_id': bid, 'generation': self.blocks[bid]['gen']}
