# SPDX-License-Identifier: Apache-2.0
import heapq
import math


class Policy:
    CACHE_MODE = 'prefix'
    RELEASE_WINDOW_SECONDS = 5.0
    DEMAND_DOUBLING_US = 30_000_000

    def __init__(self, config):
        self.blocks = {}
        self.eligible = {}
        self.eligible_by_hash = {}
        self.heap = []
        self.revision = 0
        self.pending = {}
        self.request_by_ordinal = {}
        self.demand = {}
        self.admissions_by_hash = {}

    def _block(self, block_id):
        return self.blocks.setdefault(block_id, [0, None, 0, 0, 0])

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
        generation, _, depth, count, release_window = self.blocks[block_id]
        demand = self.demand.get(content_hash)
        admission_time_sum, demand_priority = demand[:2] if demand is not None else (0, 0)
        self.revision += 1
        self.eligible[block_id] = (content_hash, self.revision)
        heapq.heappush(self.heap, (
            demand is not None, demand_priority, -admission_time_sum, count,
            0 if demand is not None else release_window, -depth,
            block_id, generation, self.revision,
        ))
        if len(self.heap) > 4 * len(self.eligible) + 256:
            self.heap = [item for item in self.heap if self._current(item)]
            heapq.heapify(self.heap)

    def _current(self, item):
        entry = self.eligible.get(item[6])
        return entry is not None and entry[1] == item[8]

    def _change_demand(self, content_hash, request_id, delta, admitted_at):
        admissions = self.admissions_by_hash.get(content_hash)
        previous = self.demand.get(content_hash)
        previous_oldest = next(iter(admissions), None) if admissions else None
        if delta > 0:
            if admissions is None:
                admissions = {}
                self.admissions_by_hash[content_hash] = admissions
            admissions[request_id] = admitted_at
        else:
            del admissions[request_id]

        if admissions:
            oldest_admission = next(iter(admissions.values()))
            interval = self.DEMAND_DOUBLING_US
            if previous is None:
                admission_time_sum = admitted_at
                weighted_count = 1.0
            else:
                admission_time_sum = previous[0] + delta * admitted_at
                if delta < 0 and request_id == previous_oldest:
                    # Rebase to the earliest remaining admission to keep weights bounded.
                    weighted_count = math.fsum(
                        2.0 ** ((oldest_admission - timestamp) / interval)
                        for timestamp in admissions.values()
                    )
                else:
                    weight = 2.0 ** ((oldest_admission - admitted_at) / interval)
                    weighted_count = max(1.0, previous[2] + delta * weight)
            demand_priority = interval * math.log2(weighted_count) - oldest_admission
            self.demand[content_hash] = (admission_time_sum, demand_priority, weighted_count)
        else:
            del self.admissions_by_hash[content_hash]
            self.demand.pop(content_hash, None)
        for block_id in self.eligible_by_hash.get(content_hash, ()):
            self._refresh(block_id)

    def _retire(self, request_id):
        record = self.pending.pop(request_id, None)
        if record is None:
            return
        ordinal, hashes, admitted_at = record
        if ordinal is not None:
            self.request_by_ordinal.pop(ordinal, None)
        for content_hash in hashes:
            self._change_demand(content_hash, request_id, -1, admitted_at)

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
            block[:] = [event.get('generation', block[0] + 1), None, 0, 0, 0]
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
                    block[:] = [generation, None, 0, 0, 0]
                content_hash = event.get('content_hash', block[1])
                block[1] = str(content_hash) if content_hash is not None else None
                block[2] = event.get('depth', event.get('num_hashed_tokens', block[2]))
                now = event.get('now', event.get('time'))
                if now is not None:
                    block[4] = int(now // self.RELEASE_WINDOW_SECONDS)
                self.eligible[block_id] = (block[1], 0)
                self.eligible_by_hash.setdefault(block[1], set()).add(block_id)
                self._refresh(block_id)
        elif kind == 'sequence_step' and event['is_prefill']:
            for current_id in event['block_ids']:
                self._block(current_id)[3] += 1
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
                now = event.get('now')
                if now is None:
                    now = event.get('time')
                admitted_at = round(now * 1_000_000) if now is not None else 0
                self.pending[request_id] = (ordinal, hashes, admitted_at)
                if ordinal is not None:
                    self.request_by_ordinal[ordinal] = request_id
                for content_hash in hashes:
                    self._change_demand(content_hash, request_id, 1, admitted_at)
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
                block_id, generation = item[6:8]
                self._remove(block_id)
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache blocks')
