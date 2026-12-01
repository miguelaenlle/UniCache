# SPDX-License-Identifier: Apache-2.0
# Complete editable standalone v2 policy; no simulator imports.
import enum, heapq, math, os, random, time
from abc import ABC, abstractmethod
from collections import OrderedDict, deque, defaultdict
from functools import lru_cache
from types import SimpleNamespace
from typing import Dict, List, Tuple, Union
import numpy as np
from scipy.stats import expon

class _QuietLogger:

    def __getattr__(self, name):
        return lambda *args, **kwargs: None
logger = _QuietLogger()
BASELINE = 'LRU'

class TaskType(str, enum.Enum):
    MULTI_TURN_TEXT = 'multi_turn_text'
    MULTI_TURN_FILE = 'multi_turn_file'
    MULTI_TURN_IMAGE = 'multi_turn_image'
    MULTI_TURN_SEARCH = 'multi_turn_search'
    MULTI_TURN_AGENTIC = 'multi_turn_agentic'
    SINGLE_TURN = 'single_turn'
    SINGLE_TURN_RANDOM = 'single_turn_random'
    DEFAULT = 'default'

class BlockType(str, enum.Enum):
    PREFILL_SYSTEM = 'prefill_system'
    PREFILL_SHARED = 'prefill_shared'
    PREFILL_NOT_SHARED = 'prefill_not_shared'
    DECODE = 'decode'
    DEFAULT = 'default'

class Evictor(ABC):
    """The Evictor subclasses should be used by the BlockAllocator class to
    handle eviction of freed Blocks.
    """

    @abstractmethod
    def __init__(self):
        pass

    @abstractmethod
    def __contains__(self, block_id: int) -> bool:
        pass

    @abstractmethod
    def evict(self) -> Tuple[int, int]:
        """Runs the eviction algorithm and returns the evicted block's
        content hash along with physical block id along with physical block id
        """
        pass

    @abstractmethod
    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int, last_accessed: float):
        """Adds block to the evictor, making it a candidate for eviction"""
        pass

    @abstractmethod
    def update(self, block_id: int, last_accessed: float):
        """Update corresponding block's access time in metadata"""
        pass

    @abstractmethod
    def remove(self, block_id: int):
        """Remove a given block id from the cache."""
        pass

    @property
    @abstractmethod
    def num_blocks(self) -> int:
        pass

class BlockMetaData:
    """Data structure for storing key data describe cached block, so that
    evitor could use to make its decision which one to choose for eviction

    Here we use physical block id as the dict key, as there maybe several
    blocks with the same content hash, but their physical id is unique.
    """

    def __init__(self, content_hash: int, num_hashed_tokens: int, last_accessed: float):
        self.content_hash = content_hash
        self.num_hashed_tokens = num_hashed_tokens
        self.last_accessed = last_accessed

class LRUEvictor(Evictor):
    """Evicts in a least-recently-used order using the last_accessed timestamp
    that's recorded in the Block. If there are multiple blocks with
    the same last_accessed time, then the one with the largest num_hashed_tokens
    will be evicted. If two blocks each have the lowest last_accessed time and
    highest num_hashed_tokens value, then one will be chose arbitrarily
    """
    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, BlockMetaData] = {}
        self.priority_queue = []

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def evict(self, protected=None) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError('No usable cache memory left')
        # Skip blocks whose hash is demanded by an admitted-but-not-started request.
        deferred = []
        found = None
        while self.priority_queue:
            item = heapq.heappop(self.priority_queue)
            last_accessed, _, block_id, content_hash = item
            if block_id in self.free_table and self.free_table[block_id].last_accessed == last_accessed:
                if protected and self.free_table[block_id].content_hash in protected and len(deferred) < 4096:
                    deferred.append(item)
                    continue
                found = (block_id, content_hash)
                break
        if found is None and deferred:
            item = deferred.pop(0)
            found = (item[2], item[3])
        for item in deferred:
            heapq.heappush(self.priority_queue, item)
        if found is None:
            raise ValueError('No usable cache memory left')
        self.free_table.pop(found[0])
        return found

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int, last_accessed: float):
        self.free_table[block_id] = BlockMetaData(content_hash, num_hashed_tokens, last_accessed)
        heapq.heappush(self.priority_queue, (last_accessed, -num_hashed_tokens, block_id, content_hash))
        self._cleanup_if_necessary()

    def update(self, block_id: int, last_accessed: float):
        block = self.free_table[block_id]
        block.last_accessed = last_accessed
        heapq.heappush(self.priority_queue, (last_accessed, -block.num_hashed_tokens, block_id, block.content_hash))
        self._cleanup_if_necessary()

    def _cleanup_if_necessary(self):
        if len(self.priority_queue) > LRUEvictor.CLEANUP_THRESHOLD * len(self.free_table):
            self._cleanup()

    def _cleanup(self):
        new_priority_queue: List[Tuple[float, int, int, int]] = []
        for block_id, block in self.free_table.items():
            new_priority_queue.append((block.last_accessed, -block.num_hashed_tokens, block_id, block.content_hash))
        heapq.heapify(new_priority_queue)
        self.priority_queue = new_priority_queue

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError("Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)
'Editable raw-event bookkeeping copied into standalone v2 reference sources.\n\nThis file deliberately has no simulator imports. The source generator prepends only\nselected algorithm definitions and public numerical dependencies. No hidden native\nbaseline is consulted at runtime.\n'

class _Clock:
    now = 0.0

    def get_current_time(self):
        return self.now

def get_global_output_simulator():
    return _OUTPUT

def _category(key, random_class=False):
    if key.startswith(('ShareGPT-multi-turn', 'text_ShareGPT-multi-turn')):
        return TaskType.MULTI_TURN_TEXT
    for prefix, task in [('image_', TaskType.MULTI_TURN_IMAGE), ('search_', TaskType.MULTI_TURN_SEARCH), ('file_', TaskType.MULTI_TURN_FILE)]:
        if key.startswith(prefix + 'ShareGPT-multi-turn'):
            return task
    if key.startswith('alfred_'):
        return TaskType.MULTI_TURN_AGENTIC
    if random_class and key.startswith(('apps_', 'mind2web_')):
        return TaskType.SINGLE_TURN_RANDOM
    return TaskType.SINGLE_TURN

class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        global GLOBAL_TIMER, GLOBAL_SIMULATOR_CONFIG, GLOBAL_WA_HELPER
        global GLOBAL_ONLINE_OPT_HELPER, _OUTPUT
        self.config = config
        GLOBAL_TIMER = _Clock()
        GLOBAL_SIMULATOR_CONFIG = SimpleNamespace(eviction_policy='LRU', simulator_enable_virtual_time=True, simulator_num_gpu_blocks=config.get('gpu_blocks', config.get('capacity', config.get('num_blocks', 50000))), tail_first=False, head_first=False)
        GLOBAL_ONLINE_OPT_HELPER = None
        _OUTPUT = None
        self.algorithm = LRUEvictor()
        self.blocks = {}
        self.steps = {}
        self.block_size = config.get('block_size', 8)
        self.known_admissions = set()
        self.demand = defaultdict(int)
        self.req_hashes = {}
        # Distinct-access counts keyed by content hash (survive eviction, like a ghost list).
        self.hcount = {}
        # EMA of victim idle age; scales the frequency bonus to the trace's time scale.
        self.age_ema = 0.0
        # ARC-like ghost list: evicted hash -> its count at eviction; misses on ghosts steer BETA.
        self.ghost = OrderedDict()
        self.beta = self.BETA

    BETA = 0.15
    BETA_MIN = 0.0
    BETA_MAX = 1.0
    BETA_STEP = 0.004
    GHOST_MAX = 200000
    # Soft 2Q: extra protection (in units of EMA victim age) once a hash has been reused.
    REUSED = 0.0

    def _drop_demand(self, rid):
        hs = self.req_hashes.pop(rid, None)
        if hs:
            for h in hs:
                c = self.demand.get(h, 0) - 1
                if c <= 0:
                    self.demand.pop(h, None)
                else:
                    self.demand[h] = c

    def _block(self, block_id):
        return self.blocks.setdefault(block_id, {'generation': 0, 'content_hash': None, 'depth': 0, 'active': True, 'last': -1, 'first': -1, 'count': 0, 'last_hit': -1, 'task': TaskType.DEFAULT, 'is_decode': None})

    def _reset_active(self, b, new_content=False):
        b['active'] = True
        b['last'] = -1
        if new_content:
            b.update(count=0, task=TaskType.DEFAULT, is_decode=None)
        if new_content:
            b.update(first=-1, last_hit=-1)

    def _access(self, ids, now, step):
        task = _category(step.get('workload_class', ''), False)
        out = step.get('output_tokens_len', 0)
        decode_n = (out - 1) // self.block_size + 1 if out else 0
        for i, block_id in enumerate(ids):
            b = self._block(block_id)
            eligible = block_id in self.algorithm
            is_decode = decode_n > 0 and i >= len(ids) - decode_n
            h = b['content_hash']
            bonus = 0.0
            if h is not None:
                c = self.hcount.get(h, 0) + 1
                self.hcount[h] = c
                bonus = self.age_ema * (self.beta * math.log2(c) + (self.REUSED if c >= 2 else 0.0))
            b['raw'] = now
            if eligible:
                self.algorithm.update(block_id, now + bonus)
            else:
                b['last'] = now + bonus

    def _eligible(self, block_id, event):
        b = self._block(block_id)
        b['content_hash'] = str(event.get('content_hash', b['content_hash']))
        b['depth'] = event.get('depth', event.get('num_hashed_tokens', b['depth']))
        b['generation'] = event.get('generation', b['generation'])
        args = [block_id, b['content_hash'], b['depth']]
        args += [b['last']]
        self.algorithm.add(*args)
        b['active'] = False
        b['last'] = -1

    def on_event(self, event):
        GLOBAL_TIMER.now = event.get('time', event.get('now', GLOBAL_TIMER.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.algorithm = type(self.algorithm)()
            self.blocks.clear()
            self.steps.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            self._reset_active(b, True)
            b['generation'] = event.get('generation', b['generation'] + 1)
        elif kind in ('hash_binding', 'block_changed'):
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b['content_hash'] = str(event['content_hash'])
            b['depth'] = event.get('depth', event.get('prefix_tokens', b['depth']))
        elif kind in ('activation', 'active', 'block_activated') and event.get('refcount', 1) == 1:
            if block_id in self.algorithm:
                self.algorithm.remove(block_id)
            self._reset_active(self._block(block_id))
        elif kind in ('eligible', 'eligibility_changed'):
            if event.get('eligible', True):
                self._eligible(block_id, event)
            else:
                if block_id in self.algorithm:
                    self.algorithm.remove(block_id)
                self._reset_active(self._block(block_id))
        elif kind == 'request_admitted':
            rid = event.get('request_id')
            hs = [str(h) for h in (event.get('prefix_hashes') or [])]
            if rid is not None and hs and rid not in self.req_hashes:
                self.req_hashes[rid] = hs
                for h in hs:
                    self.demand[h] += 1
        elif kind == 'request_finished':
            self._drop_demand(event.get('request_id'))
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id', event.get('seq_id'))] = event
            self._drop_demand(event.get('request_id'))
        elif kind == 'sequence_release':
            step = event.get('last_step') or self.steps.get(event.get('sequence_id', event.get('seq_id')))
            if step:
                self._access(event['block_ids'], step.get('now', step.get('time', GLOBAL_TIMER.now)), step)
            self.steps.pop(event.get('sequence_id', event.get('seq_id')), None)
        elif kind == 'lookup_completed' and event.get('miss', not event.get('hit', True)):
            h = event.get('content_hash')
            c = self.ghost.pop(str(h), None) if h is not None else None
            if c is not None:
                # Regretted a reused hash -> protect frequency more; regretted a one-off -> favour recency.
                if c >= 2:
                    self.beta = min(self.BETA_MAX, self.beta + self.BETA_STEP)
                else:
                    self.beta = max(self.BETA_MIN, self.beta - self.BETA_STEP)
        elif kind == 'block_evicted':
            pass

    def evict(self, context):
        GLOBAL_TIMER.now = context['now']
        block_id, h = self.algorithm.evict(self.demand)
        if h is not None:
            self.ghost[h] = self.hcount.get(h, 0)
            self.ghost.move_to_end(h)
            if len(self.ghost) > self.GHOST_MAX:
                self.ghost.popitem(last=False)
        raw = self.blocks[block_id].get('raw', -1)
        if raw is not None and raw >= 0:
            age = max(0.0, context['now'] - raw)
            self.age_ema = age if self.age_ema == 0.0 else 0.995 * self.age_ema + 0.005 * age
        return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
