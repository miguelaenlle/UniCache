# SPDX-License-Identifier: Apache-2.0
import heapq
import math


class Policy:
    CACHE_MODE = 'prefix'
    _DECAY_RATE = math.log(2.0) / 60.0
    _UNTOUCHED = -math.inf

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.eligible_by_hash = {}
        self.heap = []
        self.revision = 0
        self.pending = {}
        self.request_by_ordinal = {}
        self.demand = {}

    def _block(self, block_id):
        return self.blocks.setdefault(block_id, [0, None, 0, self._UNTOUCHED])

    def _remove(self, block_id):
        entry = self.eligible.pop(block_id, None)
        if entry is None:
            return
        content_hash = entry[0]
        members = self.eligible_by_hash[content_hash]
        members.remove(block_id)
        if not members:
            del self.eligible_by_hash[content_hash]

    def _refresh(self, block_id):
        content_hash, _ = self.eligible[block_id]
        generation, _, depth, score = self.blocks[block_id]
        self.revision += 1
        self.eligible[block_id] = (content_hash, self.revision)
        heapq.heappush(self.heap, (content_hash in self.demand, score, -depth,
                                   block_id, generation, self.revision))
        if len(self.heap) > 4 * len(self.eligible) + 256:
            self.heap = [item for item in self.heap if self._current(item)]
            heapq.heapify(self.heap)

    def _current(self, item):
        entry = self.eligible.get(item[3])
        return entry is not None and entry[1] == item[5]

    def _change_demand(self, content_hash, delta):
        previous = self.demand.get(content_hash, 0)
        current = previous + delta
        if current:
            self.demand[content_hash] = current
        else:
            self.demand.pop(content_hash, None)
        if bool(previous) != bool(current):
            for block_id in self.eligible_by_hash.get(content_hash, ()):
                self._refresh(block_id)

    def _retire(self, request_id):
        record = self.pending.pop(request_id, None)
        if record is None:
            return
        ordinal, hashes = record
        if ordinal is not None:
            self.request_by_ordinal.pop(ordinal, None)
        for content_hash in hashes:
            self._change_demand(content_hash, -1)

    def on_event(self, event):
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.blocks.clear()
            self.eligible.clear()
            self.eligible_by_hash.clear()
            self.heap.clear()
        elif kind in ('block_allocated', 'block_created'):
            block = self._block(block_id)
            self._remove(block_id)
            block[:] = [event.get('generation', block[0] + 1), None, 0,
                        self._UNTOUCHED]
        elif kind in ('hash_binding', 'block_changed'):
            block = self._block(block_id)
            if event.get('content_hash') is not None:
                block[1] = str(event['content_hash'])
            block[2] = event.get('depth', event.get('prefix_tokens', block[2]))
        elif kind in ('activation', 'active', 'block_activated'):
            if event.get('refcount', 1) == 1:
                self._remove(block_id)
        elif kind in ('eligible', 'eligibility_changed'):
            block = self._block(block_id)
            generation = event.get('generation', block[0])
            if generation < block[0]:
                return
            self._remove(block_id)
            if event.get('eligible', True):
                if generation != block[0]:
                    block[:] = [generation, None, 0, self._UNTOUCHED]
                content_hash = event.get('content_hash', block[1])
                block[1] = str(content_hash) if content_hash is not None else None
                block[2] = event.get('depth', event.get('num_hashed_tokens', block[2]))
                self.eligible[block_id] = (block[1], 0)
                self.eligible_by_hash.setdefault(block[1], set()).add(block_id)
                self._refresh(block_id)
        elif kind == 'sequence_step' and event['is_prefill']:
            contribution = event.get('now', event.get('time', 0.0)) * self._DECAY_RATE
            # The current-time decay factor is common to every heap entry.
            for current_id in event['block_ids']:
                block = self._block(current_id)
                old_score = block[3]
                if old_score == self._UNTOUCHED:
                    block[3] = contribution
                else:
                    block[3] = max(old_score, contribution) + math.log1p(
                        math.exp(-abs(old_score - contribution)))
                if current_id in self.eligible:
                    self._refresh(current_id)
        elif kind == 'request_admitted':
            ordinal = event.get('ordinal')
            request_id = event.get('request_id')
            if request_id is None or request_id in self.pending:
                return
            hashes = {str(value) for value in (event.get('prefix_hashes') or ())
                      if value is not None}
            if hashes:
                self.pending[request_id] = (ordinal, hashes)
                if ordinal is not None:
                    self.request_by_ordinal[ordinal] = request_id
                for content_hash in hashes:
                    self._change_demand(content_hash, 1)
        elif kind == 'prefill_accounted':
            request_id = self.request_by_ordinal.get(event.get('ordinal'))
            if request_id is None:
                request_id = event.get('request_id')
            self._retire(request_id)
        elif kind == 'request_finished':
            self._retire(event.get('request_id'))
        elif kind == 'block_evicted':
            block = self.blocks.get(block_id)
            if block is not None and event.get('generation', block[0]) == block[0]:
                self._remove(block_id)

    def evict(self, context):
        while self.heap:
            item = heapq.heappop(self.heap)
            if self._current(item):
                block_id, generation = item[3:5]
                self._remove(block_id)
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache blocks')
