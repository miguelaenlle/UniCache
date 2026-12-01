# SPDX-License-Identifier: Apache-2.0
import heapq
import math
from collections import defaultdict, deque
from itertools import islice


TURN_PARAMS = {
    'text': (4.77, 1.279),
    'image': (4.4449, 1.09066),
    'search': (4.961663, 1.13877),
    'file': (5.07658, 1.06383),
    'agentic': (1.81, 1.092),
}
SCORED_QUEUES = ('single', 'text', 'file', 'image', 'search', 'agentic')
QUEUES = ('evict_first',) + SCORED_QUEUES
NO_DEMAND = (0, 0)
HEAD_DEMAND_BONUS = 2
NEAR_TERM_REQUESTS = 8
DISTANT_DEMAND_CAP = 1


def category(workload):
    if workload.startswith(('ShareGPT-multi-turn', 'text_ShareGPT-multi-turn')):
        return 'text'
    for name in ('image', 'search', 'file'):
        if workload.startswith(name + '_ShareGPT-multi-turn'):
            return name
    if workload.startswith('alfred_'):
        return 'agentic'
    if workload.startswith(('apps_', 'mind2web_')):
        return 'random'
    return 'single'


class Block:
    __slots__ = ('generation', 'identity', 'depth', 'last', 'count', 'queue',
                 'eligible', 'version', 'evicted')

    def __init__(self, generation):
        self.generation = generation
        self.identity = None
        self.depth = 0
        self.last = -1.0
        self.count = 0
        self.queue = 'single'
        self.eligible = False
        self.version = 0
        self.evicted = False

    def reset_access(self):
        self.last = -1.0
        self.count = 0
        self.queue = 'single'


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.block_size = config.get('block_size', 8)
        self.capacity = config.get('capacity', config.get('gpu_blocks', 4096))
        self.now = 0.0
        self.version = 0
        self.pending = {}
        self.demand = {}
        self.admission_order = 0
        self.head_order = 0
        self.near_term_cutoff = 0
        self.parents = {}
        self.children = defaultdict(list)
        self.hits = {name: deque(maxlen=500) for name in SCORED_QUEUES}
        self.hit_totals = dict.fromkeys(SCORED_QUEUES, 0.0)
        self.hit_scale = dict.fromkeys(SCORED_QUEUES, 1.0)
        self.ordinal = 0
        self._clear_cache()

    def _clear_cache(self):
        self.blocks = {}
        self.steps = {}
        self.eligible_by_hash = defaultdict(set)
        self.bound_counts = {}
        self.missing = set()
        self.blocked = set()
        self.heaps = {name: [] for name in QUEUES}
        self.queue_counts = dict.fromkeys(QUEUES, 0)
        self.eligible_count = 0
        self.heap_entries = 0
        self.alpha = dict.fromkeys(SCORED_QUEUES, 1.0)
        self.last_alpha_update = -1

    def _entry(self, block_id, block):
        requests = self.demand.get(block.identity)
        demand = NO_DEMAND
        if requests:
            earliest = next(iter(requests))
            if earliest == self.head_order:
                demand = (len(requests) + HEAD_DEMAND_BONUS, -earliest)
            elif earliest <= self.near_term_cutoff:
                demand = (len(requests) + 1, -earliest)
            elif block.identity not in self.blocked:
                demand = (min(len(requests), DISTANT_DEMAND_CAP), -earliest)
        if block.queue == 'single':
            rank = (-block.depth, block.count, block.last)
        elif block.queue == 'evict_first':
            rank = (-block.depth, block.last)
        else:
            rank = (block.last, -block.depth)
        return (demand, rank, block_id, block.version)

    def _push(self, block_id, block):
        self.version += 1
        block.version = self.version
        heapq.heappush(self.heaps[block.queue], self._entry(block_id, block))
        self.heap_entries += 1

    def _compact(self):
        if self.heap_entries <= 8 * max(self.capacity, self.eligible_count):
            return
        self.heaps = {name: [] for name in QUEUES}
        for block_id, block in self.blocks.items():
            if block.eligible:
                self.heaps[block.queue].append(self._entry(block_id, block))
        for heap in self.heaps.values():
            heapq.heapify(heap)
        self.heap_entries = self.eligible_count

    def _remove(self, block_id, block):
        if not block.eligible:
            return
        block.eligible = False
        self.eligible_count -= 1
        self.queue_counts[block.queue] -= 1
        members = self.eligible_by_hash[block.identity]
        members.remove(block_id)
        if not members:
            del self.eligible_by_hash[block.identity]

    def _add(self, block_id, block):
        block.eligible = True
        self.eligible_count += 1
        self.queue_counts[block.queue] += 1
        self.eligible_by_hash[block.identity].add(block_id)
        self._push(block_id, block)

    def _refresh_demand(self, identity):
        for block_id in self.eligible_by_hash.get(identity, ()):
            self._push(block_id, self.blocks[block_id])

    def _propagate_gap(self, roots, blocked):
        stack = list(roots)
        while stack:
            identity = stack.pop()
            if (identity in self.blocked) == blocked:
                continue
            if blocked:
                self.blocked.add(identity)
            else:
                self.blocked.remove(identity)
            requests = self.demand.get(identity)
            if requests and next(iter(requests)) > self.near_term_cutoff:
                self._refresh_demand(identity)
            if identity not in self.missing:
                stack.extend(self.children.get(identity, ()))

    def _observe_prefix(self, identities):
        parent = None
        for identity in identities:
            if identity is not None and identity not in self.parents:
                self.parents[identity] = parent
                if parent is not None:
                    self.children[parent].append(identity)
                    if parent in self.missing or parent in self.blocked:
                        self._propagate_gap((identity,), True)
            parent = identity

    def _drop_binding(self, block, confirmed):
        identity = block.identity
        if identity is None or block.evicted:
            return
        remaining = self.bound_counts[identity] - 1
        if remaining:
            self.bound_counts[identity] = remaining
            return
        del self.bound_counts[identity]
        if confirmed and identity not in self.missing:
            self.missing.add(identity)
            if identity not in self.blocked:
                self._propagate_gap(self.children.get(identity, ()), True)

    def _bind(self, block, identity):
        if identity == block.identity:
            return
        self._drop_binding(block, False)
        block.identity = identity
        self.bound_counts[identity] = self.bound_counts.get(identity, 0) + 1
        if identity in self.missing:
            self.missing.remove(identity)
            if identity not in self.blocked:
                self._propagate_gap(self.children.get(identity, ()), False)

    def _end_pending(self, request_id):
        pending = self.pending.pop(request_id, None)
        if pending is None:
            return
        order, hashes = pending
        refresh = hashes
        if order == self.head_order:
            self.head_order, next_hashes = next(iter(self.pending.values()), (0, ()))
            refresh = hashes.union(next_hashes)
        if order <= self.near_term_cutoff:
            if len(self.pending) >= NEAR_TERM_REQUESTS:
                self.near_term_cutoff, entering = next(islice(
                    self.pending.values(), NEAR_TERM_REQUESTS - 1, None))
                refresh = refresh.union(entering)
            else:
                self.near_term_cutoff = self.admission_order if self.pending else 0
        for identity in hashes:
            requests = self.demand[identity]
            del requests[order]
            if not requests:
                del self.demand[identity]
        for identity in refresh:
            self._refresh_demand(identity)

    def _access(self, ids, now, step):
        name = category(step.get('workload_class') or '')
        output = step.get('output_tokens_len') or 0
        decode_blocks = (output + self.block_size - 1) // self.block_size
        prompt_blocks = len(ids) - decode_blocks
        for index, block_id in enumerate(ids):
            block = self.blocks.get(block_id)
            if block is None or block.evicted:
                continue
            decode = index >= prompt_blocks
            was_eligible = block.eligible
            if was_eligible:
                self._remove(block_id, block)
            block.last = now
            block.count += int(was_eligible or not decode)
            block.queue = ('evict_first' if name == 'random' or
                           (name == 'single' and decode) else name)
            if was_eligible:
                self._add(block_id, block)

    def _account(self, event):
        self.ordinal = event.get('accounting_ordinal', event.get('ordinal', self.ordinal + 1))
        name = event.get('category', event.get('task_category', 'single'))
        if name not in self.hits:
            name = category(str(name))
        for queue in SCORED_QUEUES:
            if queue != name:
                self.hit_scale[queue] *= 0.95
        if name not in self.hits:
            return
        window = self.hits[name]
        scale = self.hit_scale[name]
        if scale < 1e-60:
            window = deque((value * scale for value in window), maxlen=500)
            self.hits[name] = window
            self.hit_totals[name] = sum(window)
            self.hit_scale[name] = scale = 1.0
        if len(window) == window.maxlen:
            self.hit_totals[name] -= window[0]
        value = event.get('hit_tokens', event.get('cached_prompt_tokens', 0)) / scale
        window.append(value)
        self.hit_totals[name] += value

    def _update_alpha(self):
        if self.ordinal % 10 or self.last_alpha_update == self.ordinal:
            return
        self.last_alpha_update = self.ordinal
        totals = {name: self.hit_totals[name] * self.hit_scale[name] for name in SCORED_QUEUES}
        total_hits = sum(totals.values()) + 0.001
        cache = self.eligible_count + 0.001
        efficiency = {
            name: hits / total_hits / (len(self.heaps[name]) / cache + 0.001)
            for name, hits in totals.items() if hits > 0 and self.queue_counts[name]
        }
        if not efficiency:
            return
        mean = sum(efficiency.values()) / len(efficiency) + 0.001
        scaled = {name: (value / mean) ** 5 for name, value in efficiency.items()}
        center = sum(scaled.values()) / len(scaled)
        spread = math.sqrt(sum((value - center) ** 2 for value in scaled.values()) / len(scaled))
        lo = max(0.001, center - 2 * spread)
        hi = min(10.0, center + 2 * spread)
        for name, value in scaled.items():
            self.alpha[name] = min(hi, max(lo, 0.1 * self.alpha[name] + 0.9 * value))

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        if kind == 'cache_reset':
            self._clear_cache()
            return
        if kind == 'request_admitted':
            request_id = event.get('request_id')
            if request_id is not None and request_id not in self.pending:
                identities = [str(identity) if identity is not None else None
                              for identity in event.get('prefix_hashes', ())]
                self._observe_prefix(identities)
                hashes = set(identities)
                hashes.discard(None)
                self.admission_order += 1
                order = self.admission_order
                if not self.pending:
                    self.head_order = order
                self.pending[request_id] = (order, hashes)
                if len(self.pending) <= NEAR_TERM_REQUESTS:
                    self.near_term_cutoff = order
                for identity in hashes:
                    self.demand.setdefault(identity, {})[order] = None
                    self._refresh_demand(identity)
            return
        if kind == 'request_finished':
            self._end_pending(event.get('request_id'))
            return
        if kind == 'sequence_step':
            self.steps[event.get('sequence_id', event.get('seq_id'))] = event
            self._end_pending(event.get('request_id'))
            return
        if kind == 'sequence_release':
            sequence_id = event.get('sequence_id', event.get('seq_id'))
            previous = self.steps.pop(sequence_id, None)
            step = event.get('last_step') or previous
            if step:
                self._end_pending(step.get('request_id'))
                self._access(event.get('block_ids', step.get('block_ids', ())),
                             step.get('now', step.get('time', self.now)), step)
            return
        if kind == 'prefill_accounted':
            self._account(event)
            return
        if kind not in ('block_allocated', 'block_created', 'hash_binding', 'block_changed',
                        'activation', 'active', 'block_activated', 'eligible',
                        'eligibility_changed', 'block_evicted'):
            return
        block_id = event.get('block_id')
        if block_id is None:
            return
        block = self.blocks.get(block_id)
        generation = event.get('generation')
        if kind in ('block_allocated', 'block_created'):
            if generation is None:
                generation = block.generation + 1 if block else 1
            if block is not None:
                if generation < block.generation:
                    return
                self._remove(block_id, block)
                self._drop_binding(block, False)
            self.blocks[block_id] = Block(generation)
            return
        if block is None or (generation is not None and generation > block.generation):
            if kind == 'block_evicted':
                return
            if block is not None:
                self._remove(block_id, block)
                self._drop_binding(block, False)
            block = self.blocks[block_id] = Block(generation if generation is not None else 0)
        if generation is not None and generation != block.generation:
            return
        if kind == 'block_evicted':
            self._remove(block_id, block)
            self._drop_binding(block, True)
            del self.blocks[block_id]
        elif block.evicted:
            return
        elif kind in ('hash_binding', 'block_changed', 'eligible', 'eligibility_changed'):
            binding = kind in ('hash_binding', 'block_changed')
            eligible = block.eligible if binding else event.get('eligible', True)
            self._remove(block_id, block)
            identity = event.get('content_hash')
            if identity is not None:
                self._bind(block, str(identity))
            block.depth = event.get('depth', event.get('num_hashed_tokens',
                                    event.get('prefix_tokens', block.depth)))
            if eligible:
                self._add(block_id, block)
            elif not binding:
                block.reset_access()
        elif event.get('refcount', 1) == 1:
            self._remove(block_id, block)
            block.reset_access()

    def _head(self, name):
        heap = self.heaps[name]
        while heap:
            entry = heap[0]
            block = self.blocks.get(entry[2])
            if block is not None and block.eligible and block.version == entry[3]:
                return entry
            heapq.heappop(heap)
            self.heap_entries -= 1
        return None

    def _score(self, block, now):
        name = block.queue
        elapsed = max(0.0, now - block.last)
        age = int(elapsed)
        if name == 'single':
            offset = max(0.0, min(1.0, 1.0 - block.depth / 2048.0))
            return self.alpha[name] * offset * math.exp(-(age if age < 20000 else elapsed) / 600.0)
        mu, sigma = TURN_PARAMS[name]
        survival = 1.0 if age == 0 else 1.0 - 0.5 * (1.0 + math.erf(
            (math.log(age) - mu) / (sigma * math.sqrt(2.0))))
        return self.alpha[name] * survival

    def evict(self, context):
        self._compact()
        first = self._head('evict_first')
        if first is not None and first[0] == NO_DEMAND:
            victim = first[2]
        else:
            candidates = [entry for name in SCORED_QUEUES
                          if (entry := self._head(name)) is not None]
            min_demand = min((entry[0] for entry in candidates), default=(math.inf, 0))
            if first is not None and first[0] <= min_demand:
                victim = first[2]
            else:
                self._update_alpha()
                best_score = math.inf
                best_depth = -1
                victim = None
                for entry in candidates:
                    if entry[0] != min_demand:
                        continue
                    block_id = entry[2]
                    block = self.blocks[block_id]
                    score = self._score(block, context['now'])
                    if score < best_score or (abs(score - best_score) <= 1e-9 and block.depth > best_depth):
                        victim = block_id
                        best_score = score
                        best_depth = block.depth
        if victim is None:
            raise RuntimeError('Eviction requested with no eligible blocks')
        block = self.blocks[victim]
        heapq.heappop(self.heaps[block.queue])
        self.heap_entries -= 1
        self._remove(victim, block)
        self._drop_binding(block, True)
        block.evicted = True
        return {'block_id': victim, 'generation': block.generation}
