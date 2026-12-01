# SPDX-License-Identifier: Apache-2.0
import heapq


class Policy:
    CACHE_MODE = 'prefix'
    REUSE_CREDIT_SECONDS = 30.0
    PENDING_CREDIT_SECONDS = 60.0

    def __init__(self, config):
        self.now = 0.0
        self.blocks = {}
        self.steps = {}
        self.eligible = {}
        self.eligible_by_hash = {}
        self.heap = []
        self.pending = {}
        self.demand = {}

    def _block(self, block_id):
        block = self.blocks.get(block_id)
        if block is None:
            # Generation, depth, last access, reused, content hash.
            block = [0, 0, -1.0, False, None]
            self.blocks[block_id] = block
        return block

    def _remove(self, block_id):
        if self.eligible.pop(block_id, None) is None:
            return
        content_hash = self.blocks[block_id][4]
        if content_hash is not None:
            ids = self.eligible_by_hash[content_hash]
            ids.remove(block_id)
            if not ids:
                del self.eligible_by_hash[content_hash]

    def _queue(self, block_id, block):
        generation, depth, last_access, reused, content_hash = block
        if block_id not in self.eligible and content_hash is not None:
            self.eligible_by_hash.setdefault(content_hash, set()).add(block_id)
        priority = last_access
        if reused and last_access >= 0.0:
            priority += self.REUSE_CREDIT_SECONDS
        if content_hash in self.demand:
            priority = max(priority, self.now if last_access < 0.0 else last_access)
            priority += self.PENDING_CREDIT_SECONDS
        entry = (priority, -depth, block_id, generation)
        self.eligible[block_id] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 4 * len(self.eligible) + 256:
            self.heap = list(self.eligible.values())
            heapq.heapify(self.heap)

    def _change_demand(self, hashes, delta):
        for content_hash in hashes:
            previous = self.demand.get(content_hash, 0)
            current = previous + delta
            if current:
                self.demand[content_hash] = current
            else:
                del self.demand[content_hash]
            if not previous or not current:
                for block_id in self.eligible_by_hash.get(content_hash, ()):
                    self._queue(block_id, self.blocks[block_id])

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'request_admitted':
            ordinal = event.get('ordinal')
            if ordinal is not None and ordinal not in self.pending:
                hashes = set(event.get('prefix_hashes') or ())
                if hashes:
                    self.pending[ordinal] = hashes
                    self._change_demand(hashes, 1)
        elif kind == 'prefill_accounted':
            hashes = self.pending.pop(event.get('ordinal'), ())
            self._change_demand(hashes, -1)
        elif kind == 'cache_reset':
            self.blocks.clear()
            self.steps.clear()
            self.eligible.clear()
            self.eligible_by_hash.clear()
            self.heap.clear()
        elif kind in ('block_allocated', 'block_created'):
            block = self._block(block_id)
            self._remove(block_id)
            block[:] = [event.get('generation', block[0] + 1), 0, -1.0, False, event.get('content_hash')]
        elif kind in ('hash_binding', 'block_changed'):
            block = self._block(block_id)
            if event.get('generation', block[0]) == block[0]:
                was_eligible = block_id in self.eligible
                self._remove(block_id)
                block[1] = event.get('depth', event.get('prefix_tokens', block[1]))
                block[4] = event.get('content_hash', block[4])
                if was_eligible:
                    self._queue(block_id, block)
        elif kind in ('activation', 'active', 'block_activated'):
            block = self._block(block_id)
            if event.get('generation', block[0]) == block[0]:
                block[3] = True
                if event.get('refcount', 1) == 1:
                    self._remove(block_id)
                    block[2] = -1.0
                elif block_id in self.eligible:
                    self._queue(block_id, block)
        elif kind in ('eligible', 'eligibility_changed'):
            block = self._block(block_id)
            generation = event.get('generation', block[0])
            if event.get('eligible', True):
                self._remove(block_id)
                if generation != block[0]:
                    block[:] = [generation, 0, -1.0, False, None]
                block[1] = event.get('depth', event.get('num_hashed_tokens', block[1]))
                block[4] = event.get('content_hash', block[4])
                self._queue(block_id, block)
            elif generation == block[0]:
                self._remove(block_id)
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
            entry = self.eligible.get(block_id)
            if entry is not None and event.get('generation', entry[3]) == entry[3]:
                self._remove(block_id)

    def evict(self, context):
        while self.heap:
            entry = heapq.heappop(self.heap)
            _, _, block_id, generation = entry
            if self.eligible.get(block_id) is entry:
                self._remove(block_id)
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible block generations')
