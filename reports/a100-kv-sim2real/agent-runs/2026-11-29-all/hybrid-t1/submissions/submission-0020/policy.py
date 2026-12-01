# SPDX-License-Identifier: Apache-2.0
import heapq


class Policy:
    CACHE_MODE = 'prefix'
    REUSE_CREDIT_SECONDS = 30.0
    BURST_CREDIT_SECONDS = 15.0
    BURST_GAP_SECONDS = 2.0
    PREFILL_AGE_FRACTION = 0.25
    MAX_PREFILL_AGE_SECONDS = 3.0

    def __init__(self, config):
        self.now = 0.0
        self.blocks = {}
        self.steps = {}
        self.first_prefills = {}
        self.eligible = {}
        self.heap = []

    def _block(self, block_id):
        block = self.blocks.get(block_id)
        if block is None:
            # Generation, depth, last access, reuse credit, last release access.
            block = [0, 0, -1.0, 0.0, -1.0]
            self.blocks[block_id] = block
        return block

    def _queue(self, block_id, block):
        generation, depth, last_access, reuse_credit, _ = block
        priority = last_access
        if last_access >= 0.0:
            priority += reuse_credit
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
            self.first_prefills.clear()
            self.eligible.clear()
            self.heap.clear()
        elif kind in ('block_allocated', 'block_created'):
            block = self._block(block_id)
            self.eligible.pop(block_id, None)
            block[:] = [event.get('generation', block[0] + 1), 0, -1.0, 0.0, -1.0]
        elif kind in ('hash_binding', 'block_changed'):
            block = self._block(block_id)
            block[1] = event.get('depth', event.get('prefix_tokens', block[1]))
            if block_id in self.eligible:
                self._queue(block_id, block)
        elif kind in ('activation', 'active', 'block_activated'):
            block = self._block(block_id)
            if event.get('generation', block[0]) == block[0]:
                if block[3] == 0.0:
                    credit = self.REUSE_CREDIT_SECONDS
                    last_release_access = block[4]
                    if last_release_access >= 0.0:
                        gap = self.now - last_release_access
                        if 0.0 <= gap < self.BURST_GAP_SECONDS:
                            credit = self.BURST_CREDIT_SECONDS
                    block[3] = credit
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
                    block[:] = [generation, 0, -1.0, 0.0, -1.0]
                block[1] = event.get('depth', event.get('num_hashed_tokens', block[1]))
                self._queue(block_id, block)
            elif generation == block[0]:
                self.eligible.pop(block_id, None)
                block[2] = -1.0
        elif kind == 'sequence_step':
            seq_id = event.get('sequence_id', event.get('seq_id'))
            self.steps[seq_id] = event
            if event.get('is_prefill') and seq_id not in self.first_prefills:
                prefill_time = event.get('now', event.get('time', self.now))
                self.first_prefills[seq_id] = (prefill_time, event.get('prompt_tokens_len') or 0)
        elif kind == 'sequence_release':
            seq_id = event.get('sequence_id', event.get('seq_id'))
            previous_step = self.steps.pop(seq_id, None)
            first_prefill = self.first_prefills.pop(seq_id, None)
            step = event.get('last_step') or previous_step
            if step:
                access_time = step.get('now', step.get('time', self.now))
                prompt_access_time = access_time
                prompt_tokens = 0
                if first_prefill is not None:
                    prefill_time, first_prompt_tokens = first_prefill
                    prompt_tokens = step.get('prompt_tokens_len') or first_prompt_tokens
                    elapsed = max(0.0, access_time - prefill_time)
                    prompt_access_time -= min(self.MAX_PREFILL_AGE_SECONDS,
                                              self.PREFILL_AGE_FRACTION * elapsed)
                for released_id in event['block_ids']:
                    block = self._block(released_id)
                    if 0 < block[1] <= prompt_tokens:
                        block[2] = prompt_access_time
                    else:
                        block[2] = access_time
                    block[4] = max(block[4], access_time)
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
