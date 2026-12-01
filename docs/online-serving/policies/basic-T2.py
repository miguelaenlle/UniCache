# SPDX-License-Identifier: Apache-2.0
# Complete editable standalone v2 policy; no simulator imports.
# Reuse-aware LRU: recency key boosted by (ghost-persistent) per-hash hit counts,
# scaled by an online estimate of the typical reuse gap.
import heapq, math
from typing import Dict

BASELINE = 'LRU'

ALPHA = 6.0       # boost per log2(1+hits), in units of the reuse-gap estimate
TAU0 = 30.0          # initial reuse-gap estimate (virtual seconds)
TAU_EMA = 0.02
MAX_HITS = 64
GAMMA = 0.0         # weight of the per-workload-class reuse probability


class ScoredEvictor:
    """Lazy min-heap keyed by an arbitrary priority (lower evicted first)."""

    def __init__(self):
        self.free_table: Dict[int, float] = {}
        self.priority_queue = []

    def __contains__(self, block_id):
        return block_id in self.free_table

    def evict(self):
        while self.priority_queue:
            key, tie, block_id = heapq.heappop(self.priority_queue)
            if self.free_table.get(block_id) == key:
                self.free_table.pop(block_id)
                return block_id
        raise ValueError('No usable cache memory left')

    def add(self, block_id, key, tie):
        self.free_table[block_id] = key
        heapq.heappush(self.priority_queue, (key, tie, block_id))
        if len(self.priority_queue) > 50 * max(1, len(self.free_table)):
            self.priority_queue = [e for e in self.priority_queue if self.free_table.get(e[2]) == e[0]]
            heapq.heapify(self.priority_queue)

    def remove(self, block_id):
        self.free_table.pop(block_id, None)


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.config = config
        self.now = 0.0
        self.algorithm = ScoredEvictor()
        self.blocks = {}
        self.steps = {}
        self.block_size = config.get('block_size', 16)
        self.hash_hits = {}      # content_hash -> reuse count (survives eviction)
        self.tau = TAU0
        self.hash_class = {}     # content_hash -> workload class of first releasing request
        self.class_new = {}      # class -> distinct hashes first seen
        self.class_reused = {}   # class -> of those, hashes later reused

    def _block(self, block_id):
        return self.blocks.setdefault(block_id, {'generation': 0, 'content_hash': None, 'depth': 0, 'last': -1})

    def _class_p(self, ch):
        c = self.hash_class.get(ch)
        if c is None:
            return 0.0
        return (self.class_reused.get(c, 0) + 1.0) / (self.class_new.get(c, 0) + 2.0)

    def _key(self, b, last):
        ch = b['content_hash']
        h = self.hash_hits.get(ch, 0)
        return last + ALPHA * self.tau * (math.sqrt(min(h, MAX_HITS)) +GAMMA * self._class_p(ch))

    def _push(self, block_id, b, last):
        b['qlast'] = last
        self.algorithm.add(block_id, self._key(b, last), -b['depth'])

    def _access(self, ids, now, cls):
        for block_id in ids:
            b = self._block(block_id)
            ch = b['content_hash']
            if ch is not None and ch not in self.hash_class:
                self.hash_class[ch] = cls
                self.class_new[cls] = self.class_new.get(cls, 0) + 1
            if block_id in self.algorithm:
                self._push(block_id, b, now)
            else:
                b['last'] = now

    def _eligible(self, block_id, event):
        b = self._block(block_id)
        if event.get('content_hash') is not None:
            b['content_hash'] = str(event['content_hash'])
        b['depth'] = event.get('depth', b['depth'])
        b['generation'] = event.get('generation', b['generation'])
        self._push(block_id, b, b['last'])
        b['last'] = -1

    def _hit(self, block_id, event):
        b = self._block(block_id)
        h = event.get('content_hash')
        h = str(h) if h is not None else b['content_hash']
        if h is None:
            return
        b['content_hash'] = h
        prev = self.hash_hits.get(h, 0)
        self.hash_hits[h] = prev + 1
        if prev == 0 and h in self.hash_class:
            c = self.hash_class[h]
            self.class_reused[c] = self.class_reused.get(c, 0) + 1
        if block_id in self.algorithm:
            last = b.get('qlast', -1)
            if last >= 0:
                gap = self.now - last
                if gap > 0:
                    self.tau += TAU_EMA * (gap - self.tau)

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.algorithm = ScoredEvictor()
            self.blocks.clear()
            self.steps.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            b['last'] = -1
            b['generation'] = event.get('generation', b['generation'] + 1)
        elif kind == 'hash_binding':
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b['content_hash'] = str(event['content_hash'])
            b['depth'] = event.get('depth', b['depth'])
        elif kind == 'block_activated':
            self._hit(block_id, event)
            if event.get('refcount', 1) == 1:
                self.algorithm.remove(block_id)
                self._block(block_id)['last'] = -1
        elif kind == 'eligibility_changed':
            if event.get('eligible', True):
                self._eligible(block_id, event)
            else:
                self.algorithm.remove(block_id)
                self._block(block_id)['last'] = -1
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            if step:
                self._access(event['block_ids'], step.get('now', step.get('time', self.now)),
                             str(step.get('workload_class', '')))
            self.steps.pop(sid, None)

    def evict(self, context):
        self.now = context['now']
        block_id = self.algorithm.evict()
        return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
