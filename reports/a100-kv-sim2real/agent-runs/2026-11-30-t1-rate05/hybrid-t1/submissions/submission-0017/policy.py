# SPDX-License-Identifier: Apache-2.0
import heapq
import math
from collections import OrderedDict


class Policy:
    CACHE_MODE = 'prefix'
    RELEASE_WINDOW_SECONDS = 5.0
    DEMAND_DOUBLING_SECONDS = 30.0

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
        self.reused_hashes = OrderedDict()
        self.history_limit = 2 * config.get('capacity', 4096)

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
        waiting_requests, admission_time_sum, demand_priority = self.demand.get(
            content_hash, (0, 0, 0)
        )
        if not waiting_requests and content_hash in self.reused_hashes:
            count += 1
        self.revision += 1
        self.eligible[block_id] = (content_hash, self.revision)
        heapq.heappush(self.heap, (
            bool(waiting_requests), demand_priority, -admission_time_sum, count,
            0 if waiting_requests else release_window, -depth,
            block_id, generation, self.revision,
        ))
        if len(self.heap) > 4 * len(self.eligible) + 256:
            self.heap = [item for item in self.heap if self._current(item)]
            heapq.heapify(self.heap)

    def _current(self, item):
        entry = self.eligible.get(item[6])
        return entry is not None and entry[1] == item[8]

    def _remember_reuse(self, content_hash):
        if content_hash in self.reused_hashes:
            self.reused_hashes.move_to_end(content_hash)
            return
        self.reused_hashes[content_hash] = None
        if len(self.reused_hashes) > self.history_limit:
            expired_hash, _ = self.reused_hashes.popitem(last=False)
            for block_id in self.eligible_by_hash.get(expired_hash, ()):
                self._refresh(block_id)
        for block_id in self.eligible_by_hash.get(content_hash, ()):
            self._refresh(block_id)

    def _change_demand(self, content_hash, request_id, delta, admitted_at):
        admissions = self.admissions_by_hash.get(content_hash)
        if delta > 0:
            if admissions is None:
                admissions = {}
                self.admissions_by_hash[content_hash] = admissions
            admissions[request_id] = admitted_at
        else:
            del admissions[request_id]

        if admissions:
            count = len(admissions)
            _, admission_time_sum, _ = self.demand.get(content_hash, (0, 0, 0))
            admission_time_sum += delta * admitted_at
            oldest_admission = next(iter(admissions.values()))
            count_bonus = self.DEMAND_DOUBLING_SECONDS * 1_000_000 * math.log2(count)
            self.demand[content_hash] = (
                count, admission_time_sum, count_bonus - oldest_admission,
            )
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
                if block[1] is not None and block[3] >= 2:
                    self._remember_reuse(block[1])

    def evict(self, context):
        while self.heap:
            item = heapq.heappop(self.heap)
            if self._current(item):
                block_id, generation = item[6:8]
                self._remove(block_id)
                return {'block_id': block_id, 'generation': generation}
        raise ValueError('No eligible cache blocks')
