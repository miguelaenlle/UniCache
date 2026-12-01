# SPDX-License-Identifier: Apache-2.0
import heapq
from collections import OrderedDict


class _Block:
    __slots__ = ('generation', 'content_hash', 'depth', 'count', 'entry',
                 'last_prefill')

    def __init__(self, generation):
        self.generation = generation
        self.content_hash = None
        self.depth = 0
        self.count = 0
        self.entry = None
        self.last_prefill = 0.0


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.eligible_by_hash = {}
        self.heap = []
        self.pending = {}
        self.demand = {}
        self.admission_index = 0
        self.evicted_counts = OrderedDict()
        self.single_prefill_evictions = OrderedDict()
        self.history_limit = 16384
        self.single_prefill_reuse_window = 180.0
        block_size = config.get('block_size', 16)
        self.recency_tokens_per_second = (0.0, 0.0, block_size / 32.0,
                                          block_size / 8.0)

    def _remove(self, block_id, block):
        if block.entry is None:
            return
        del self.eligible[block_id]
        bucket = self.eligible_by_hash[block.content_hash]
        bucket.remove(block_id)
        if not bucket:
            del self.eligible_by_hash[block.content_hash]
        block.entry = None

    def _push(self, block_id, block):
        content_hash = block.content_hash
        if block.entry is None:
            self.eligible_by_hash.setdefault(content_hash, set()).add(block_id)
        admissions = self.demand.get(content_hash)
        demand_count = len(admissions) if admissions is not None else 0
        oldest_admission = next(iter(admissions)) if admissions is not None else 0
        count = block.count
        depth_priority = -block.depth
        if demand_count == 0:
            previous_generation = self.single_prefill_evictions.get(content_hash)
            recent_return = (
                count > 0 and previous_generation is not None
                and previous_generation is not block
                and abs(block.last_prefill - previous_generation.last_prefill)
                <= self.single_prefill_reuse_window
            )
            if recent_return or content_hash in self.evicted_counts:
                count += 1
            count = min(count, 3)
            depth_priority += block.last_prefill * self.recency_tokens_per_second[count]
        entry = (demand_count, -oldest_admission, count, depth_priority,
                 -block.depth, block_id, block.generation)
        block.entry = entry
        self.eligible[block_id] = entry
        heapq.heappush(self.heap, entry)
        if len(self.heap) > 4 * len(self.eligible) + 256:
            self.heap = list(self.eligible.values())
            heapq.heapify(self.heap)

    def _refresh(self, content_hash):
        for block_id in self.eligible_by_hash.get(content_hash, ()):
            self._push(block_id, self.blocks[block_id])

    def _remember(self, block):
        content_hash = block.content_hash
        if content_hash is None or block.count == 0:
            return
        already_known = content_hash in self.evicted_counts
        if block.count == 1:
            if already_known:
                return
            previous_generation = self.single_prefill_evictions.get(content_hash)
            if previous_generation is block:
                return
            if (previous_generation is None
                    or abs(block.last_prefill - previous_generation.last_prefill)
                    > self.single_prefill_reuse_window):
                if (previous_generation is not None
                        and previous_generation.last_prefill > block.last_prefill):
                    return
                self.single_prefill_evictions[content_hash] = block
                self.single_prefill_evictions.move_to_end(content_hash)
                self._refresh(content_hash)
                if len(self.single_prefill_evictions) > self.history_limit:
                    expired_hash, _ = self.single_prefill_evictions.popitem(last=False)
                    self._refresh(expired_hash)
                return
        self.single_prefill_evictions.pop(content_hash, None)
        self.evicted_counts[content_hash] = None
        self.evicted_counts.move_to_end(content_hash)
        if not already_known:
            self._refresh(content_hash)
        if len(self.evicted_counts) > self.history_limit:
            expired_hash, _ = self.evicted_counts.popitem(last=False)
            self._refresh(expired_hash)

    def _clear_request(self, request_id):
        pending = self.pending.pop(request_id, None)
        if pending is None:
            return
        admission_index, hashes = pending
        for content_hash in hashes:
            admissions = self.demand[content_hash]
            del admissions[admission_index]
            if not admissions:
                del self.demand[content_hash]
            self._refresh(content_hash)

    def _bind(self, block_id, block, event):
        content_hash = event.get('content_hash')
        if content_hash is not None:
            content_hash = str(content_hash)
        else:
            content_hash = block.content_hash
        depth = event.get('depth', event.get('num_hashed_tokens',
                          event.get('prefix_tokens', block.depth)))
        if content_hash == block.content_hash and depth == block.depth:
            return
        eligible = block.entry is not None
        if eligible:
            self._remove(block_id, block)
        block.content_hash = content_hash
        block.depth = depth
        if eligible:
            self._push(block_id, block)

    def on_event(self, event):
        kind = event['kind']
        if kind == 'cache_reset':
            self.blocks.clear()
            self.eligible.clear()
            self.eligible_by_hash.clear()
            self.heap.clear()
            return

        if kind == 'request_admitted':
            request_id = event.get('request_id')
            if request_id is not None:
                self._clear_request(request_id)
                hashes = {str(value) for value in event.get('prefix_hashes') or ()
                          if value is not None}
                if hashes:
                    self.admission_index += 1
                    admission_index = self.admission_index
                    self.pending[request_id] = (admission_index, hashes)
                    for content_hash in hashes:
                        self.demand.setdefault(content_hash, {})[admission_index] = None
                        self._refresh(content_hash)
            return

        if kind == 'request_finished':
            self._clear_request(event.get('request_id'))
            return

        if kind == 'sequence_step':
            if event['is_prefill']:
                self._clear_request(event.get('request_id'))
                now = event.get('now', event.get('time', 0.0))
                for block_id in event['block_ids']:
                    block = self.blocks.get(block_id)
                    if block is None:
                        block = self.blocks[block_id] = _Block(0)
                    block.count += 1
                    block.last_prefill = now
                    if block.entry is not None:
                        self._push(block_id, block)
            return

        block_id = event.get('block_id')
        if block_id is None:
            return
        block = self.blocks.get(block_id)
        generation = event.get('generation')
        if kind in ('block_allocated', 'block_created'):
            if generation is None:
                generation = 0 if block is None else block.generation + (kind == 'block_allocated')
            if block is None or generation > block.generation:
                if block is not None:
                    self._remove(block_id, block)
                block = self.blocks[block_id] = _Block(generation)
            if generation == block.generation:
                self._remove(block_id, block)
                self._bind(block_id, block, event)
            return

        if kind in ('eligibility_changed', 'eligible') and event.get('eligible', True):
            if block is None or (generation is not None and generation > block.generation):
                if block is not None:
                    self._remove(block_id, block)
                block = self.blocks[block_id] = _Block(0 if generation is None else generation)
            if generation is None or generation == block.generation:
                self._remove(block_id, block)
                self._bind(block_id, block, event)
                self._push(block_id, block)
            return

        if block is None or (generation is not None and generation != block.generation):
            return
        if kind in ('hash_binding', 'block_changed'):
            self._bind(block_id, block, event)
        elif kind == 'block_evicted':
            self._remove(block_id, block)
            self._remember(block)
        elif kind in ('eligibility_changed', 'eligible', 'activation', 'active',
                      'block_activated'):
            self._remove(block_id, block)
        elif kind == 'refcount_changed' and (event.get('refcount') or 0) > 0:
            self._remove(block_id, block)

    def evict(self, context):
        while self.heap:
            entry = heapq.heappop(self.heap)
            block_id, generation = entry[-2:]
            if self.eligible.get(block_id) is entry:
                self._remove(block_id, self.blocks[block_id])
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache blocks')
