# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: recency + frequency-aware (ghost-remembered) eviction.
import heapq, math

BASELINE = 'LRU'

# Tunables
BETA = 1.0          # bonus per log2(1+hits), in units of the observed eviction age
EMA_ALPHA = 0.02    # smoothing of the eviction age
MAX_HITS = 64


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 16)
        self.blocks = {}        # block_id -> [generation, hash, depth, last]
        self.heap = []          # (prio, -depth, block_id, generation, stamp)
        self.free = {}          # block_id -> stamp (eligible blocks)
        self.stamp = 0
        self.steps = {}
        self.hits = {}          # content_hash -> reuse count (survives eviction)
        self.age = None
        self.now = 0.0

    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = self.blocks[block_id] = [0, None, 0, -1.0]
        return b

    def _bonus(self, h):
        if self.age is None or h is None:
            return 0.0
        n = self.hits.get(h, 0)
        if n <= 0:
            return 0.0
        return BETA * self.age * math.log2(1 + min(n, MAX_HITS))

    def _push(self, block_id):
        b = self.blocks[block_id]
        self.stamp += 1
        self.free[block_id] = self.stamp
        last = b[3] if b[3] >= 0 else self.now
        b[3] = last
        heapq.heappush(self.heap, (last + self._bonus(b[1]), -b[2], block_id, b[0], self.stamp))
        if len(self.heap) > 50 * max(1, len(self.free)) + 1000:
            self._rebuild()

    def _rebuild(self):
        h = []
        for block_id, st in self.free.items():
            b = self.blocks[block_id]
            h.append((b[3] + self._bonus(b[1]), -b[2], block_id, b[0], st))
        heapq.heapify(h)
        self.heap = h

    def _remove(self, block_id):
        self.free.pop(block_id, None)

    def on_event(self, event):
        self.now = event.get('time', self.now)
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.blocks.clear(); self.heap = []; self.free.clear(); self.steps.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            if kind == 'block_allocated' or b[1] is None:
                self._remove(block_id)
                b[0] = event.get('generation', b[0] + 1)
                b[1] = None; b[2] = 0; b[3] = -1.0
            else:
                b[0] = event.get('generation', b[0])
        elif kind == 'hash_binding':
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b[1] = str(event['content_hash'])
            b[2] = event.get('depth', b[2])
        elif kind == 'block_activated':
            b = self._block(block_id)
            h = event.get('content_hash')
            h = str(h) if h is not None else b[1]
            if h is not None:
                self.hits[h] = self.hits.get(h, 0) + 1
            if block_id in self.free:
                self._remove(block_id)
            b[3] = -1.0
        elif kind == 'eligibility_changed':
            b = self._block(block_id)
            if event.get('eligible', True):
                if event.get('content_hash') is not None:
                    b[1] = str(event['content_hash'])
                b[2] = event.get('depth', b[2])
                b[0] = event.get('generation', b[0])
                self._push(block_id)
            else:
                self._remove(block_id)
                b[3] = -1.0
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            if step:
                t = step.get('now', step.get('time', self.now))
                for bid in event.get('block_ids') or ():
                    b = self._block(bid)
                    b[3] = t
                    if bid in self.free:
                        self._push(bid)
            self.steps.pop(sid, None)

    def evict(self, context):
        self.now = context['now']
        heap = self.heap
        while heap:
            prio, nd, block_id, gen, st = heapq.heappop(heap)
            if self.free.get(block_id) == st:
                del self.free[block_id]
                b = self.blocks[block_id]
                age = self.now - b[3]
                if age >= 0:
                    self.age = age if self.age is None else (1 - EMA_ALPHA) * self.age + EMA_ALPHA * age
                h = b[1]
                if h is not None and self.hits.get(h, 0) == 0:
                    self.hits.pop(h, None)
                return {'block_id': block_id, 'generation': b[0]}
        raise ValueError('No usable cache memory left')
