# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: frequency- and depth-aware LRU over prefix blocks.
import heapq, math
from collections import defaultdict


class Policy:
    CACHE_MODE = 'prefix'

    # priority = last_access + age_ema * (BETA*log2(count) - GAMMA*depth/(depth+DREF))
    BETA = 0.3
    GAMMA = 0.3
    DREF = 2048.0
    # Count reuse via hits (block_activated) in addition to request releases.
    HIT_BONUS = 0.0

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 16)
        self._reset_cache()
        self.hcount = {}
        self.age_ema = 0.0

    def _reset_cache(self):
        self.blocks = {}
        self.free = {}
        self.heap = []
        self.steps = {}

    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = {'generation': 0, 'hash': None, 'depth': 0, 'last': -1.0, 'raw': -1.0}
            self.blocks[block_id] = b
        return b

    def _prio(self, b, t):
        c = self.hcount.get(b['hash'], 1) if b['hash'] is not None else 1
        adj = self.BETA * math.log2(max(1, c))
        if self.GAMMA:
            d = b['depth'] or 0
            adj -= self.GAMMA * d / (d + self.DREF)
        return t + self.age_ema * adj

    def _push(self, block_id, prio):
        b = self.blocks[block_id]
        self.free[block_id] = prio
        heapq.heappush(self.heap, (prio, -(b['depth'] or 0), block_id))
        if len(self.heap) > 50 * max(1, len(self.free)) + 1000:
            self.heap = [(p, -(self.blocks[i]['depth'] or 0), i) for i, p in self.free.items()]
            heapq.heapify(self.heap)

    def _access(self, ids, now):
        for block_id in ids:
            b = self._block(block_id)
            h = b['hash']
            if h is not None:
                self.hcount[h] = self.hcount.get(h, 0) + 1
            b['raw'] = now
            p = self._prio(b, now)
            if block_id in self.free:
                self._push(block_id, p)
            else:
                b['last'] = p

    def on_event(self, event):
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self._reset_cache()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            b['generation'] = event.get('generation', b['generation'] + 1)
            b['last'] = -1.0
            b['raw'] = -1.0
            self.free.pop(block_id, None)
        elif kind == 'hash_binding':
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b['hash'] = str(event['content_hash'])
            b['depth'] = event.get('depth', b['depth'])
        elif kind == 'block_activated':
            b = self._block(block_id)
            if self.HIT_BONUS and b['hash'] is not None:
                self.hcount[b['hash']] = self.hcount.get(b['hash'], 0) + self.HIT_BONUS
            if event.get('refcount', 1) == 1:
                self.free.pop(block_id, None)
                b['last'] = -1.0
        elif kind == 'eligibility_changed':
            b = self._block(block_id)
            if event.get('eligible', True):
                if event.get('content_hash') is not None:
                    b['hash'] = str(event['content_hash'])
                b['depth'] = event.get('depth', b['depth'])
                b['generation'] = event.get('generation', b['generation'])
                self._push(block_id, b['last'])
                b['last'] = -1.0
            else:
                self.free.pop(block_id, None)
                b['last'] = -1.0
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            if step:
                self._access(event.get('block_ids') or [], step.get('now', step.get('time', event.get('time', 0.0))))
            self.steps.pop(sid, None)

    def evict(self, context):
        while self.heap:
            prio, _, block_id = heapq.heappop(self.heap)
            if self.free.get(block_id) == prio:
                del self.free[block_id]
                b = self.blocks[block_id]
                if b['raw'] >= 0:
                    age = max(0.0, context['now'] - b['raw'])
                    self.age_ema = age if self.age_ema == 0.0 else 0.995 * self.age_ema + 0.005 * age
                return {'block_id': block_id, 'generation': b['generation']}
        # Fallback: rebuild from free table.
        block_id = min(self.free, key=self.free.get)
        del self.free[block_id]
        return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
