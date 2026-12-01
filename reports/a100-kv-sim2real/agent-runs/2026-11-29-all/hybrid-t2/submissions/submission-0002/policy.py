# SPDX-License-Identifier: Apache-2.0
import heapq
import math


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
    DEMAND_LOG_BOOST = 2.0

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.eligible_by_hash = {}
        self.heap = []
        self.now = 0.0
        self.demand = {}
        self.pending = {}
        self.request_ordinals = {}

    def _publish(self, block_id, block):
        score = (math.log2(block.mass) + block.last_access / self.HALF_LIFE
                 if block.mass else -math.inf)
        if block.content_hash in self.demand:
            score = max(score, self.now / self.HALF_LIFE) + self.DEMAND_LOG_BOOST
        entry = (score, -block.depth, block_id, block.generation)
        if block_id not in self.eligible and block.content_hash is not None:
            self.eligible_by_hash.setdefault(block.content_hash, set()).add(block_id)
        self.eligible[block_id] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 4 * len(self.eligible) + 128:
            self.heap = list(self.eligible.values())
            heapq.heapify(self.heap)

    def _remove_eligible(self, block_id, block):
        if self.eligible.pop(block_id, None) is None or block.content_hash is None:
            return
        ids = self.eligible_by_hash[block.content_hash]
        ids.remove(block_id)
        if not ids:
            del self.eligible_by_hash[block.content_hash]

    def _observe_identity(self, block_id, block, content_hash):
        if content_hash is not None and content_hash != block.content_hash:
            was_eligible = block_id in self.eligible
            self._remove_eligible(block_id, block)
            block.content_hash = content_hash
            if was_eligible:
                self._publish(block_id, block)
        elif block_id in self.eligible:
            self._publish(block_id, block)

    def _change_demand(self, content_hash, delta):
        previous = self.demand.get(content_hash, 0)
        current = previous + delta
        if current:
            self.demand[content_hash] = current
        else:
            del self.demand[content_hash]
        if bool(previous) != bool(current):
            for block_id in self.eligible_by_hash.get(content_hash, ()):
                self._publish(block_id, self.blocks[block_id])

    def _clear_request(self, ordinal):
        pending = self.pending.pop(ordinal, None)
        if pending is None:
            return
        request_id, hashes = pending
        if request_id is not None:
            self.request_ordinals.pop(request_id, None)
        for content_hash in hashes:
            self._change_demand(content_hash, -1)

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        if kind == 'request_admitted':
            ordinal = event.get('ordinal')
            if ordinal is None or ordinal in self.pending:
                return
            hashes = {value for value in (event.get('prefix_hashes') or ())
                      if isinstance(value, str)}
            if hashes:
                request_id = event.get('request_id')
                self.pending[ordinal] = (request_id, hashes)
                if request_id is not None:
                    self.request_ordinals[request_id] = ordinal
                for content_hash in hashes:
                    self._change_demand(content_hash, 1)
            return
        if kind == 'prefill_accounted':
            self._clear_request(event.get('ordinal'))
            return
        if kind == 'request_finished':
            self._clear_request(self.request_ordinals.get(event.get('request_id')))
            return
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
            self.eligible_by_hash.clear()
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
            if block is not None:
                self._remove_eligible(block_id, block)
            if block is None or block.generation != generation or kind == 'block_allocated':
                block = self.blocks[block_id] = _Block(generation)
            block.depth = event.get('depth', block.depth)
            self._observe_identity(block_id, block, event.get('content_hash'))
        elif kind in ('hash_binding', 'block_changed'):
            if block is None:
                block = self.blocks[block_id] = _Block(0 if generation is None else generation)
            if generation is None or generation == block.generation:
                block.depth = event.get('depth', event.get('prefix_tokens', block.depth))
                self._observe_identity(block_id, block, event.get('content_hash'))
        elif kind in ('eligible', 'eligibility_changed'):
            if event.get('eligible', True):
                if block is None or (generation is not None and generation != block.generation):
                    if block is not None:
                        self._remove_eligible(block_id, block)
                    block = self.blocks[block_id] = _Block(0 if generation is None else generation)
                else:
                    self._remove_eligible(block_id, block)
                block.depth = event.get('depth', event.get('num_hashed_tokens', block.depth))
                content_hash = event.get('content_hash')
                if content_hash is not None:
                    block.content_hash = content_hash
                self._publish(block_id, block)
            elif block is not None and (generation is None or generation == block.generation):
                self._remove_eligible(block_id, block)
        elif kind in ('activation', 'active', 'block_activated', 'refcount_changed'):
            if (event.get('refcount', 1 if kind != 'refcount_changed' else 0) > 0
                    and block is not None
                    and (generation is None or generation == block.generation)):
                self._remove_eligible(block_id, block)
        elif kind == 'block_evicted':
            if block is not None and (generation is None or generation == block.generation):
                self._remove_eligible(block_id, block)
                self.blocks.pop(block_id, None)

    def evict(self, context):
        while self.heap:
            entry = heapq.heappop(self.heap)
            _, _, block_id, generation = entry
            if self.eligible.get(block_id) is entry:
                self._remove_eligible(block_id, self.blocks[block_id])
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache block')
