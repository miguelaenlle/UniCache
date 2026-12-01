# SPDX-License-Identifier: Apache-2.0
import heapq
import math


class _Block:
    __slots__ = ('generation', 'depth', 'log_weight', 'entry')

    def __init__(self, generation):
        self.generation = generation
        self.depth = 0
        self.log_weight = -math.inf
        self.entry = None


class Policy:
    CACHE_MODE = 'prefix'
    _DECAY = math.log(2.0) / 90.0
    _LOG_PRIOR = math.log(0.5)

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.heap = []
        self.now = 0.0

    def _block(self, block_id, generation=None):
        block = self.blocks.get(block_id)
        if block is None:
            block = _Block(0 if generation is None else generation)
            self.blocks[block_id] = block
        return block

    def _remove(self, block_id, block):
        if block.entry is not None:
            self.eligible.pop(block_id, None)
            block.entry = None

    def _push(self, block_id, block):
        entry = (block.log_weight, -block.depth, block_id, block.generation)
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
                observation = self._DECAY * event.get('now', self.now)
                for block_id in event['block_ids']:
                    block = self._block(block_id)
                    old = block.log_weight
                    block.log_weight = max(old, observation) + math.log1p(
                        math.exp(-abs(old - observation))
                    )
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
                block = _Block(generation)
                self.blocks[block_id] = block
            if generation == block.generation:
                block.depth = event.get('depth', event.get('prefix_tokens', block.depth))
            return

        if kind in ('eligibility_changed', 'eligible') and event.get('eligible', True):
            if block is None or (generation is not None and generation > block.generation):
                if block is not None:
                    self._remove(block_id, block)
                    del self.blocks[block_id]
                block = self._block(block_id, generation)
            if generation is None or generation == block.generation:
                block.depth = event.get('depth', event.get('num_hashed_tokens', block.depth))
                if block.log_weight == -math.inf:
                    block.log_weight = self._DECAY * self.now + self._LOG_PRIOR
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
            _, _, block_id, generation = entry
            if self.eligible.get(block_id) is entry:
                self._remove(block_id, self.blocks[block_id])
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache blocks')
