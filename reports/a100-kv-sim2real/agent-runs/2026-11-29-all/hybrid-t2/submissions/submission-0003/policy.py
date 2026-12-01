# SPDX-License-Identifier: Apache-2.0
import heapq
import math
from collections import OrderedDict


class _Block:
    __slots__ = ('generation', 'depth', 'mass', 'last_access', 'content_hash')

    def __init__(self, generation):
        self.generation = generation
        self.depth = 0
        self.mass = 0.0
        self.last_access = 0.0
        self.content_hash = None


class Policy:
    CACHE_MODE = 'prefix'
    HALF_LIFE = 240.0

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.heap = []
        self.now = 0.0
        self.ghosts = OrderedDict()
        self.ghost_limit = 4 * int(config.get('capacity', 4096))

    def _bind(self, block, content_hash):
        if content_hash is None or content_hash == block.content_hash:
            return
        block.content_hash = content_hash
        history = self.ghosts.pop(content_hash, None)
        if history is None:
            return
        mass, last_access = history
        if not block.mass:
            block.mass = mass
            block.last_access = last_access
            return
        anchor = max(last_access, block.last_access)
        block.mass = (
            block.mass * 2.0 ** ((block.last_access - anchor) / self.HALF_LIFE)
            + mass * 2.0 ** ((last_access - anchor) / self.HALF_LIFE)
        )
        block.last_access = anchor

    def _publish(self, block_id, block):
        score = (math.log2(block.mass) + block.last_access / self.HALF_LIFE
                 if block.mass else -math.inf)
        entry = (score, -block.depth, block_id, block.generation)
        self.eligible[block_id] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 4 * len(self.eligible) + 128:
            self.heap = list(self.eligible.values())
            heapq.heapify(self.heap)

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        if kind == 'sequence_step':
            if event['is_prefill']:
                now = event.get('now', self.now)
                for block_id in event['block_ids']:
                    block = self.blocks.get(block_id)
                    if block is None:
                        block = self.blocks[block_id] = _Block(0)
                    elapsed = max(0.0, now - block.last_access)
                    block.mass = 1.0 + block.mass * (2.0 ** (-elapsed / self.HALF_LIFE))
                    block.last_access = max(now, block.last_access) if block.mass > 1.0 else now
                    if block_id in self.eligible:
                        self._publish(block_id, block)
            return
        if kind == 'cache_reset':
            self.blocks.clear()
            self.eligible.clear()
            self.heap.clear()
            return

        block_id = event.get('block_id')
        if block_id is None:
            return
        block = self.blocks.get(block_id)
        generation = event.get('generation')
        if kind in ('block_allocated', 'block_created'):
            if generation is None:
                generation = block.generation if block is not None else 0
            if block is None or block.generation != generation or kind == 'block_allocated':
                block = self.blocks[block_id] = _Block(generation)
            block.depth = event.get('depth', block.depth)
            self._bind(block, event.get('content_hash'))
            self.eligible.pop(block_id, None)
        elif kind in ('hash_binding', 'block_changed'):
            if block is None:
                block = self.blocks[block_id] = _Block(0 if generation is None else generation)
            if generation is None or generation == block.generation:
                block.depth = event.get('depth', event.get('prefix_tokens', block.depth))
                self._bind(block, event.get('content_hash'))
                if block_id in self.eligible:
                    self._publish(block_id, block)
        elif kind in ('eligible', 'eligibility_changed'):
            if event.get('eligible', True):
                if block is None or (generation is not None and generation != block.generation):
                    block = self.blocks[block_id] = _Block(0 if generation is None else generation)
                block.depth = event.get('depth', event.get('num_hashed_tokens', block.depth))
                self._bind(block, event.get('content_hash'))
                self._publish(block_id, block)
            elif block is not None and (generation is None or generation == block.generation):
                self.eligible.pop(block_id, None)
        elif kind in ('activation', 'active', 'block_activated', 'refcount_changed'):
            if (event.get('refcount', 1 if kind != 'refcount_changed' else 0) > 0
                    and block is not None
                    and (generation is None or generation == block.generation)):
                self.eligible.pop(block_id, None)
        elif kind == 'block_evicted':
            if block is not None and (generation is None or generation == block.generation):
                content_hash = event.get('content_hash') or block.content_hash
                if content_hash is not None and block.mass:
                    self.ghosts[content_hash] = (block.mass, block.last_access)
                    self.ghosts.move_to_end(content_hash)
                    if len(self.ghosts) > self.ghost_limit:
                        self.ghosts.popitem(last=False)
                self.eligible.pop(block_id, None)
                self.blocks.pop(block_id, None)

    def evict(self, context):
        while self.heap:
            entry = heapq.heappop(self.heap)
            _, _, block_id, generation = entry
            if self.eligible.get(block_id) is entry:
                del self.eligible[block_id]
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache block')
