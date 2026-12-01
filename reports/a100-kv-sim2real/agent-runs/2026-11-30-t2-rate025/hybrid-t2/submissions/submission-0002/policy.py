# SPDX-License-Identifier: Apache-2.0
import heapq


class _Block:
    __slots__ = ('generation', 'depth', 'count', 'last_access', 'entry')

    def __init__(self, generation):
        self.generation = generation
        self.depth = 0
        self.count = 0
        self.last_access = None
        self.entry = None


class Policy:
    CACHE_MODE = 'prefix'
    _SECONDS_PER_BLOCK = 1.0

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.heap = []
        self.now = 0.0
        self.depth_cost = self._SECONDS_PER_BLOCK / config.get('block_size', 16)

    def _remove(self, block_id, block):
        if block.entry is not None:
            self.eligible.pop(block_id, None)
            block.entry = None

    def _push(self, block_id, block):
        entry = (block.count, block.last_access - self.depth_cost * block.depth,
                 -block.depth, block_id, block.generation)
        block.entry = entry
        self.eligible[block_id] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 4 * len(self.eligible) + 256:
            self.heap = list(self.eligible.values())
            heapq.heapify(self.heap)

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        if kind == 'cache_reset':
            self.blocks.clear()
            self.eligible.clear()
            self.heap.clear()
            return

        if kind == 'sequence_step':
            if event['is_prefill']:
                now = event.get('now', self.now)
                for block_id in event['block_ids']:
                    block = self.blocks.get(block_id)
                    if block is None:
                        block = self.blocks[block_id] = _Block(0)
                    block.count += 1
                    block.last_access = now
                    if block.entry is not None:
                        self._push(block_id, block)
            return

        block_id = event.get('block_id')
        if block_id is None:
            return
        generation = event.get('generation')
        block = self.blocks.get(block_id)

        if kind in ('block_allocated', 'block_created'):
            if generation is None:
                generation = 0 if block is None else block.generation + (kind == 'block_allocated')
            if block is None or generation > block.generation:
                if block is not None:
                    self._remove(block_id, block)
                block = self.blocks[block_id] = _Block(generation)
            if generation == block.generation:
                block.depth = event.get('depth', event.get('prefix_tokens', block.depth))
                if block.entry is not None:
                    self._push(block_id, block)
            return

        if kind in ('eligibility_changed', 'eligible') and event.get('eligible', True):
            if block is None or (generation is not None and generation > block.generation):
                if block is not None:
                    self._remove(block_id, block)
                block = self.blocks[block_id] = _Block(0 if generation is None else generation)
            if generation is None or generation == block.generation:
                block.depth = event.get('depth', event.get('num_hashed_tokens', block.depth))
                if block.last_access is None:
                    block.last_access = self.now
                self._push(block_id, block)
            return

        if block is None or (generation is not None and generation != block.generation):
            return
        if kind in ('hash_binding', 'block_changed'):
            block.depth = event.get('depth', event.get('prefix_tokens', block.depth))
            if block.entry is not None:
                self._push(block_id, block)
        elif kind in ('eligibility_changed', 'eligible', 'activation', 'active', 'block_activated', 'block_evicted'):
            self._remove(block_id, block)
        elif kind == 'refcount_changed' and event.get('refcount', 0) > 0:
            self._remove(block_id, block)

    def evict(self, context):
        while self.heap:
            entry = heapq.heappop(self.heap)
            _, _, _, block_id, generation = entry
            if self.eligible.get(block_id) is entry:
                self._remove(block_id, self.blocks[block_id])
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache blocks')
