# SPDX-License-Identifier: Apache-2.0
import heapq
import math


class _Block:
    __slots__ = ('generation', 'depth', 'mass', 'last_access', 'retention', 'reused')

    def __init__(self, generation):
        self.generation = generation
        self.depth = 0
        self.mass = 0.0
        self.last_access = 0.0
        self.retention = 1.0
        self.reused = False


class Policy:
    CACHE_MODE = 'prefix'
    HALF_LIFE = 60.0
    FIRST_ACCESS_HALF_LIFE = 45.0
    MASS_CAP = 4.0
    REFERENCE_PROMPT_TOKENS = 1024
    FIRST_ACCESS_RETENTION = 0.8
    FULL_RETENTION_PRIOR_MASS = 0.75

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.heaps = ([], [])
        self.now = 0.0

    def _publish(self, block_id, block):
        first_access = int(bool(block.mass) and not block.reused)
        half_life = self.FIRST_ACCESS_HALF_LIFE if first_access else self.HALF_LIFE
        score = (math.log2(min(block.mass, self.MASS_CAP))
                 + block.last_access / half_life if block.mass else -math.inf)
        if block.retention < 1.0:
            score += math.log2(block.retention)
        entry = (score, -block.depth, block_id, block.generation, first_access)
        self.eligible[block_id] = entry
        heapq.heappush(self.heaps[first_access], entry)
        if len(self.heaps[0]) + len(self.heaps[1]) > 4 * len(self.eligible) + 128:
            self.heaps[0].clear()
            self.heaps[1].clear()
            for current in self.eligible.values():
                self.heaps[current[4]].append(current)
            for heap in self.heaps:
                heapq.heapify(heap)

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        if kind == 'sequence_step':
            if event['is_prefill']:
                now = event.get('now', self.now)
                prompt_tokens = event.get('prompt_tokens_len') or self.REFERENCE_PROMPT_TOKENS
                relative_length = max(0.0, prompt_tokens / self.REFERENCE_PROMPT_TOKENS)
                access_weight = max(0.75, min(1.5, math.sqrt(relative_length)))
                for block_id in event['block_ids']:
                    block = self.blocks.get(block_id)
                    if block is None:
                        block = self.blocks[block_id] = _Block(0)
                    elapsed = max(0.0, now - block.last_access)
                    half_life = self.HALF_LIFE if block.reused else self.FIRST_ACCESS_HALF_LIFE
                    prior_mass = block.mass * (2.0 ** (-elapsed / half_life))
                    block.reused = block.mass > 0.0
                    block.mass = access_weight + prior_mass
                    block.last_access = (max(now, block.last_access)
                                         if block.mass > access_weight else now)
                    prior_fraction = min(1.0, prior_mass / self.FULL_RETENTION_PRIOR_MASS)
                    block.retention = (self.FIRST_ACCESS_RETENTION
                                       + (1.0 - self.FIRST_ACCESS_RETENTION) * prior_fraction)
                    if block_id in self.eligible:
                        self._publish(block_id, block)
            return
        if kind == 'cache_reset':
            self.blocks.clear()
            self.eligible.clear()
            for heap in self.heaps:
                heap.clear()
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
        for heap in self.heaps:
            while heap and self.eligible.get(heap[0][2]) is not heap[0]:
                heapq.heappop(heap)
        regular, first = self.heaps
        if not regular and not first:
            raise ValueError('No eligible cache block')
        if regular and first:
            now = context.get('now', self.now)
            # Compare the heads in the regular heap's time coordinates.
            adjustment = now * (1.0 / self.FIRST_ACCESS_HALF_LIFE - 1.0 / self.HALF_LIFE)
            first_key = (first[0][0] - adjustment, *first[0][1:4])
            heap = first if first_key < regular[0][:4] else regular
        else:
            heap = regular or first
        _, _, block_id, generation, _ = heapq.heappop(heap)
        del self.eligible[block_id]
        return {'block_id': block_id, 'generation': generation}
