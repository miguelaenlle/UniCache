# SPDX-License-Identifier: Apache-2.0
import heapq


class Policy:
    CACHE_MODE = 'prefix'
    REUSE_CREDIT_SECONDS = 30.0
    GENERATED_TAIL_PENALTY_SECONDS = 15.0

    def __init__(self, config):
        self.now = 0.0
        self.blocks = {}
        self.steps = {}
        self.eligible = {}
        self.heap = []

    def _block(self, block_id):
        block = self.blocks.get(block_id)
        if block is None:
            # Generation, depth, last access, reused, last prompt length.
            block = [0, 0, -1.0, False, None]
            self.blocks[block_id] = block
        return block

    def _queue(self, block_id, block):
        generation, depth, last_access, reused, prompt_length = block
        priority = last_access
        if last_access >= 0.0:
            if reused:
                priority += self.REUSE_CREDIT_SECONDS
            elif prompt_length is not None and depth > prompt_length:
                priority = max(-1.0, priority - self.GENERATED_TAIL_PENALTY_SECONDS)
        entry = (priority, -depth, block_id, generation)
        self.eligible[block_id] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 4 * len(self.eligible) + 256:
            self.heap = list(self.eligible.values())
            heapq.heapify(self.heap)

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.blocks.clear()
            self.steps.clear()
            self.eligible.clear()
            self.heap.clear()
        elif kind in ('block_allocated', 'block_created'):
            block = self._block(block_id)
            self.eligible.pop(block_id, None)
            block[:] = [event.get('generation', block[0] + 1), 0, -1.0, False, None]
        elif kind in ('hash_binding', 'block_changed'):
            block = self._block(block_id)
            block[1] = event.get('depth', event.get('prefix_tokens', block[1]))
            if block_id in self.eligible:
                self._queue(block_id, block)
        elif kind in ('activation', 'active', 'block_activated'):
            block = self._block(block_id)
            if event.get('generation', block[0]) == block[0]:
                block[3] = True
                if event.get('refcount', 1) == 1:
                    self.eligible.pop(block_id, None)
                    block[2] = -1.0
                elif block_id in self.eligible:
                    self._queue(block_id, block)
        elif kind in ('eligible', 'eligibility_changed'):
            block = self._block(block_id)
            generation = event.get('generation', block[0])
            if event.get('eligible', True):
                if generation != block[0]:
                    block[:] = [generation, 0, -1.0, False, None]
                block[1] = event.get('depth', event.get('num_hashed_tokens', block[1]))
                self._queue(block_id, block)
            elif generation == block[0]:
                self.eligible.pop(block_id, None)
                block[2] = -1.0
        elif kind == 'sequence_step':
            seq_id = event.get('sequence_id', event.get('seq_id'))
            self.steps[seq_id] = event
        elif kind == 'sequence_release':
            seq_id = event.get('sequence_id', event.get('seq_id'))
            previous_step = self.steps.pop(seq_id, None)
            step = event.get('last_step') or previous_step
            if step:
                access_time = step.get('now', step.get('time', self.now))
                prompt_length = step.get('prompt_tokens_len')
                if prompt_length is None and previous_step is not None:
                    prompt_length = previous_step.get('prompt_tokens_len')
                for released_id in event['block_ids']:
                    block = self._block(released_id)
                    block[2] = access_time
                    block[4] = prompt_length
                    if released_id in self.eligible:
                        self._queue(released_id, block)
        elif kind == 'block_evicted':
            entry = self.eligible.get(block_id)
            if entry is not None and event.get('generation', entry[3]) == entry[3]:
                self.eligible.pop(block_id)

    def evict(self, context):
        while self.heap:
            entry = heapq.heappop(self.heap)
            _, _, block_id, generation = entry
            if self.eligible.get(block_id) is entry:
                del self.eligible[block_id]
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible block generations')
