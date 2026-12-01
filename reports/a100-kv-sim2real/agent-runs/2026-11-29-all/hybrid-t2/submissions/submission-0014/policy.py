# SPDX-License-Identifier: Apache-2.0
import heapq
import math


class _Block:
    __slots__ = ('generation', 'depth', 'mass', 'last_access')

    def __init__(self, generation):
        self.generation = generation
        self.depth = 0
        self.mass = 0.0
        self.last_access = 0.0


class Policy:
    CACHE_MODE = 'prefix'
    HALF_LIFE = 60.0
    MASS_CAP = 4.0
    REFERENCE_PROMPT_TOKENS = 1024
    CONTINUATION_CREDIT = 0.25

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.heap = []
        self.prompt_lengths = {}
        self.block_size = config.get('block_size', 16)
        self.now = 0.0

    def _publish(self, block_id, block):
        score = (math.log2(min(block.mass, self.MASS_CAP))
                 + block.last_access / self.HALF_LIFE
                 if block.mass else -math.inf)
        entry = (score, -block.depth, block_id, block.generation)
        self.eligible[block_id] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 4 * len(self.eligible) + 128:
            self.heap = list(self.eligible.values())
            heapq.heapify(self.heap)

    def _credit(self, block_id, block, now, weight):
        elapsed = max(0.0, now - block.last_access)
        block.mass = weight + block.mass * (2.0 ** (-elapsed / self.HALF_LIFE))
        block.last_access = max(now, block.last_access) if block.mass > weight else now
        if block_id in self.eligible:
            self._publish(block_id, block)

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        if kind == 'sequence_step':
            if event['is_prefill']:
                now = event.get('now', self.now)
                prompt_tokens = event.get('prompt_tokens_len')
                sequence_id = event.get('sequence_id')
                if sequence_id is not None and prompt_tokens is not None:
                    self.prompt_lengths[sequence_id] = prompt_tokens
                relative_length = max(0.0, (prompt_tokens or self.REFERENCE_PROMPT_TOKENS)
                                      / self.REFERENCE_PROMPT_TOKENS)
                weight = max(0.75, min(1.5, math.sqrt(relative_length)))
                for block_id in event['block_ids']:
                    block = self.blocks.get(block_id)
                    if block is None:
                        block = self.blocks[block_id] = _Block(0)
                    self._credit(block_id, block, now, weight)
            return
        if kind == 'sequence_release':
            prompt_tokens = self.prompt_lengths.pop(event.get('sequence_id'), None)
            if prompt_tokens is not None:
                first_continuation = (prompt_tokens + self.block_size - 1) // self.block_size
                block_ids = event.get('block_ids') or ()
                for index in range(first_continuation, len(block_ids)):
                    block_id = block_ids[index]
                    block = self.blocks.get(block_id)
                    if (block is not None and block.mass == 0.0
                            and block.depth == (index + 1) * self.block_size):
                        self._credit(block_id, block, self.now, self.CONTINUATION_CREDIT)
            return
        if kind == 'cache_reset':
            self.blocks.clear()
            self.eligible.clear()
            self.heap.clear()
            self.prompt_lengths.clear()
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
            self.eligible.pop(block_id, None)
        elif kind in ('hash_binding', 'block_changed'):
            if block is None:
                block = self.blocks[block_id] = _Block(0 if generation is None else generation)
            if generation is None or generation == block.generation:
                block.depth = event.get('depth', event.get('prefix_tokens', block.depth))
                if block_id in self.eligible:
                    self._publish(block_id, block)
        elif kind in ('eligible', 'eligibility_changed'):
            if event.get('eligible', True):
                if block is None or (generation is not None and generation != block.generation):
                    block = self.blocks[block_id] = _Block(0 if generation is None else generation)
                block.depth = event.get('depth', event.get('num_hashed_tokens', block.depth))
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
