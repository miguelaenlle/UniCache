# SPDX-License-Identifier: Apache-2.0
import heapq
from collections import OrderedDict


class Policy:
    CACHE_MODE = 'prefix'
    REUSE_CREDIT_SECONDS = 30.0
    GHOST_WINDOW_SECONDS = 120.0

    def __init__(self, config):
        self.now = 0.0
        self.blocks = {}
        self.steps = {}
        self.eligible = {}
        self.heap = []
        self.ghosts = OrderedDict()
        self.ghost_limit = 4 * config.get('capacity', 4096)

    def _block(self, block_id):
        block = self.blocks.get(block_id)
        if block is None:
            block = [0, 0, -1.0, False, None]
            self.blocks[block_id] = block
        return block

    def _bind_hash(self, block, event):
        content_hash = event.get('content_hash')
        if content_hash is None or content_hash == block[4]:
            return
        block[4] = content_hash
        evicted_at = self.ghosts.get(content_hash)
        if evicted_at is not None and self.now - evicted_at <= self.GHOST_WINDOW_SECONDS:
            block[3] = True

    def _queue(self, block_id, block):
        generation, depth, last_access, reused, _ = block
        priority = last_access
        if reused and last_access >= 0.0:
            priority += self.REUSE_CREDIT_SECONDS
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
            self._bind_hash(block, event)
        elif kind in ('hash_binding', 'block_changed'):
            block = self._block(block_id)
            block[1] = event.get('depth', event.get('prefix_tokens', block[1]))
            self._bind_hash(block, event)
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
                self._bind_hash(block, event)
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
                for released_id in event['block_ids']:
                    block = self._block(released_id)
                    block[2] = access_time
                    if released_id in self.eligible:
                        self._queue(released_id, block)
        elif kind == 'block_evicted':
            content_hash = event.get('content_hash')
            if content_hash is not None:
                self.ghosts[content_hash] = self.now
                self.ghosts.move_to_end(content_hash)
                if len(self.ghosts) > self.ghost_limit:
                    self.ghosts.popitem(last=False)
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
