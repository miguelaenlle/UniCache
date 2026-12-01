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
BASELINE = 'UniCache'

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

@lru_cache(maxsize=8)
def _cached_lognorm_params(mu: float, sigma: float):
    """Cache lognormal parameters to avoid recomputation."""
    return (mu, sigma, sigma * math.sqrt(2.0))

@lru_cache(maxsize=8)
def _cached_lognorm_params_v1(mu: float, sigma: float):
    """Cache lognormal parameters to avoid recomputation."""
    inv_sigma = 1.0 / sigma
    denom = sigma * math.sqrt(2.0)
    norm_const = inv_sigma / math.sqrt(2.0 * math.pi)
    return (mu, sigma, inv_sigma, denom, norm_const)

def _cached_lognorm_prob(x: float, mu: float, sigma: float) -> float:
    """Compute CDF of lognormal distribution."""
    if x <= 0:
        return 0.0
    mu, sigma, inv_sigma, denom, _ = _cached_lognorm_params_v1(mu, sigma)
    z = (math.log(x) - mu) / denom
    return 0.5 * (1.0 + math.erf(z))

def _cached_lognorm_cdf(x: float, mu: float, sigma: float) -> float:
    """Compute CDF of lognormal distribution using fast erf-based approximation."""
    if x <= 0:
        return 0.0
    mu, sigma, denom = _cached_lognorm_params(mu, sigma)
    z = (math.log(x) - mu) / denom
    return 0.5 * (1.0 + math.erf(z))
TASK_CONFIG = {TaskType.MULTI_TURN_TEXT: (4.77, 1.279, 'text'), TaskType.MULTI_TURN_IMAGE: (4.4449, 1.09066, 'image'), TaskType.MULTI_TURN_SEARCH: (4.961663, 1.13877, 'search'), TaskType.MULTI_TURN_FILE: (5.07658, 1.06383, 'file'), TaskType.MULTI_TURN_AGENTIC: (1.81, 1.092, 'agentic')}
_INV_HALF_LIFE = 1.0 / 600
_PRECOMPUTED_DECAY = [math.exp(-t * _INV_HALF_LIFE) for t in range(20000)]

class SimpleHYBRIDlockMetaData:

    def __init__(self, content_hash: int, num_hashed_tokens: int, last_accessed: float, access_count: int, task_type: TaskType, is_decode: bool, next_use: int=None):
        self.content_hash = content_hash
        self.num_hashed_tokens = num_hashed_tokens
        self.last_accessed = last_accessed
        self.task_type = task_type
        self.is_decode = is_decode
        self.access_count = access_count
        self.next_use = next_use

    def _print(self):
        print(self.__repr__())

    def __repr__(self):
        return f'SimpleHYBRIDlockMetaData(content_hash={self.content_hash}, num_hashed_tokens={self.num_hashed_tokens}, last_accessed={self.last_accessed}, task_type={self.task_type}, is_decode={self.is_decode})'

    def calculate_priority(self, max_offset=None, alpha_balance=None):
        if GLOBAL_SIMULATOR_CONFIG.simulator_enable_virtual_time:
            cur_time = GLOBAL_TIMER.get_current_time()
        else:
            cur_time = time.time()
        if alpha_balance is None or not isinstance(alpha_balance, dict):
            raise ValueError('alpha_balance must be provided as a dict')
        if max_offset is None or max_offset == 0:
            max_offset = 1
        elapsed = cur_time - self.last_accessed
        e = int(elapsed)
        get_cdf = _cached_lognorm_cdf
        task_cfg = TASK_CONFIG.get(self.task_type)
        if task_cfg is not None:
            mu, sigma, alpha_key = task_cfg
            alpha = alpha_balance.get(alpha_key, 1.0)
            reuse_prob = 1.0 - get_cdf(e, mu, sigma)
            if os.getenv('SimpleHYBRID_Disable_HIT_EFFICIENCY', '0') == '0':
                return alpha * reuse_prob
            else:
                return reuse_prob
        if self.task_type == TaskType.SINGLE_TURN:
            alpha = alpha_balance.get('single', 1.0)
            offset_factor = 1.0 - self.num_hashed_tokens / (max_offset or 1)
            offset_factor = max(0.0, min(1.0, offset_factor))
            if os.getenv('SimpleHYBRID_Disable_Single_Time_Decay', '0') == '0':
                d = _PRECOMPUTED_DECAY[e] if e < len(_PRECOMPUTED_DECAY) else math.exp(-elapsed * _INV_HALF_LIFE)
                return offset_factor * alpha * d
            elif os.getenv('SimpleHYBRID_Disable_HIT_EFFICIENCY', '0') == '0':
                return offset_factor * alpha
            else:
                return offset_factor
        return None

class SimpleHYBRIDEvictor(Evictor):
    CLEANUP_THRESHOLD = 50

    def __init__(self):
        self.free_table: Dict[int, SimpleHYBRIDlockMetaData] = {}
        self.priority_queue: Dict[str, Union[deque, List[Tuple]]] = {'evict_first': [], 'single': [], 'text': [], 'file': [], 'image': [], 'search': [], 'agentic': []}
        self.DECAY_QUEUES = ['single', 'text', 'file', 'image', 'search', 'agentic']
        self.MULTI_TURN_QUEUES = ['text', 'file', 'image', 'search', 'agentic']
        self.SINGLE_TURN_QUEUES = ['single']
        self.alpha_single = 1.0
        self.alpha_text = 1.0
        self.alpha_file = 1.0
        self.alpha_image = 1.0
        self.alpha_search = 1.0
        self.alpha_agentic = 1.0
        self.alpha_balance = {'single': self.alpha_single, 'text': self.alpha_text, 'file': self.alpha_file, 'image': self.alpha_image, 'search': self.alpha_search, 'agentic': self.alpha_agentic}
        self.max_num_first_offset = 2048
        self.output_simulator = get_global_output_simulator()
        self._last_alpha_update_step = -1
        if GLOBAL_SIMULATOR_CONFIG.eviction_policy == 'SimpleHYBRID-OPT':
            self.OPTHelper = GLOBAL_ONLINE_OPT_HELPER
            self.enable_hybrid_opt = True
        else:
            self.enable_hybrid_opt = False

    def _get_next_use(self, content_hash):
        return self.OPTHelper._get_next_use(content_hash)

    def __contains__(self, block_id: int) -> bool:
        return block_id in self.free_table

    def _select_queue_name(self, block: SimpleHYBRIDlockMetaData) -> str:
        if block.task_type == TaskType.MULTI_TURN_TEXT:
            return 'text'
        if block.task_type == TaskType.MULTI_TURN_FILE:
            return 'file'
        if block.task_type == TaskType.MULTI_TURN_IMAGE:
            return 'image'
        if block.task_type == TaskType.MULTI_TURN_SEARCH:
            return 'search'
        if block.task_type == TaskType.MULTI_TURN_AGENTIC:
            return 'agentic'
        if block.task_type == TaskType.SINGLE_TURN:
            if block.is_decode:
                return 'evict_first'
            else:
                return 'single'
        if block.task_type == TaskType.SINGLE_TURN_RANDOM:
            return 'evict_first'
        raise ValueError(f'Unknown task type: {block.task_type}')

    def evict(self) -> Tuple[int, int]:
        if self.enable_hybrid_opt:
            return self._opt_evict()
        else:
            return self._naive_evict()

    def _opt_evict(self) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError('No usable cache memory left')
        q = self.priority_queue['evict_first']
        while q:
            neg_next_use, neg_tokens, last_accessed, block_id, content_hash = heapq.heappop(q)
            if block_id not in self.free_table:
                continue
            block = self.free_table.get(block_id)
            if block.content_hash == content_hash and block.last_accessed == last_accessed:
                self.free_table.pop(block_id)
                logger.debug('Evicted block %d from evict_first', block_id)
                return (block_id, content_hash)
        candidates: Dict[str, int] = {}
        for name in self.DECAY_QUEUES:
            q = self.priority_queue[name]
            while q:
                if name in self.MULTI_TURN_QUEUES:
                    neg_next_use, last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(q)
                elif name in self.SINGLE_TURN_QUEUES:
                    neg_next_use, neg_tokens, access_count, last_accessed, block_id, content_hash = heapq.heappop(q)
                else:
                    raise ValueError(f'Unknown queue name: {name}')
                block = self.free_table.get(block_id)
                if block and (block.last_accessed == last_accessed and block.content_hash == content_hash):
                    candidates[name] = block_id
                    break
        if len(candidates) > 0:
            step = self.output_simulator.step_track
            if step % 10 == 0 and step != self._last_alpha_update_step:
                self.update_alpha_balance()
                self._last_alpha_update_step = step
            best_name, evicted_id, next_use, evicted_score, evicted_offset = (None, None, -float('inf'), float('inf'), 0)
            if len(candidates) == 1:
                evicted_id = next(iter(candidates.values()))
                evicted_block = self.free_table.pop(evicted_id)
                return (evicted_id, evicted_block.content_hash)
            else:
                for name, block_id in candidates.items():
                    block = self.free_table[block_id]
                    score = block.calculate_priority(self.max_num_first_offset, self.alpha_balance)
                    if block.next_use > next_use:
                        best_name, evicted_id, next_use, evicted_score, evicted_offset = (name, block_id, block.next_use, score, block.num_hashed_tokens)
                    elif block.next_use == next_use:
                        if score < evicted_score:
                            best_name, evicted_id, next_use, evicted_score, evicted_offset = (name, block_id, block.next_use, score, block.num_hashed_tokens)
                        elif score == evicted_score:
                            if block.num_hashed_tokens > evicted_offset:
                                best_name, evicted_id, next_use, evicted_score, evicted_offset = (name, block_id, block.next_use, score, block.num_hashed_tokens)
                evicted_block = self.free_table.pop(evicted_id)
                for name, block_id in candidates.items():
                    if block_id == evicted_id:
                        continue
                    block = self.free_table[block_id]
                    if name in self.MULTI_TURN_QUEUES:
                        heapq.heappush(self.priority_queue[name], (-block.next_use, block.last_accessed, -block.num_hashed_tokens, block_id, block.content_hash))
                    elif name in self.SINGLE_TURN_QUEUES:
                        heapq.heappush(self.priority_queue[name], (-block.next_use, -block.num_hashed_tokens, block.access_count, block.last_accessed, block_id, block.content_hash))
                    else:
                        raise ValueError(f'Unknown queue name: {name}')
            logger.debug(f'Evict block {evicted_id} from queue {best_name}')
            return (evicted_id, evicted_block.content_hash)

    def _naive_evict(self) -> Tuple[int, int]:
        if len(self.free_table) == 0:
            raise ValueError('No usable cache memory left')
        q = self.priority_queue['evict_first']
        while q:
            neg_tokens, last_accessed, block_id, content_hash = heapq.heappop(q)
            if block_id not in self.free_table:
                continue
            block = self.free_table.get(block_id)
            if block.content_hash == content_hash and block.last_accessed == last_accessed:
                self.free_table.pop(block_id)
                logger.debug('Evicted block %d from evict_first', block_id)
                return (block_id, content_hash)
        candidates: Dict[str, int] = {}
        for name in self.DECAY_QUEUES:
            q = self.priority_queue[name]
            while q:
                if name in self.MULTI_TURN_QUEUES:
                    last_accessed, neg_tokens, block_id, content_hash = heapq.heappop(q)
                elif name in self.SINGLE_TURN_QUEUES:
                    neg_tokens, access_count, last_accessed, block_id, content_hash = heapq.heappop(q)
                else:
                    raise ValueError(f'Unknown queue name: {name}')
                block = self.free_table.get(block_id)
                if block and (block.last_accessed == last_accessed and block.content_hash == content_hash):
                    candidates[name] = block_id
                    break
        if len(candidates) > 0:
            step = self.output_simulator.step_track
            if step % 10 == 0 and step != self._last_alpha_update_step:
                self.update_alpha_balance()
                self._last_alpha_update_step = step
            best_name, evicted_id, evicted_score, evicted_offset = (None, None, float('inf'), 0)
            if len(candidates) == 1:
                evicted_id = next(iter(candidates.values()))
                evicted_block = self.free_table.pop(evicted_id)
                return (evicted_id, evicted_block.content_hash)
            else:
                for name, block_id in candidates.items():
                    block = self.free_table[block_id]
                    score = block.calculate_priority(self.max_num_first_offset, self.alpha_balance)
                    if score < evicted_score:
                        best_name, evicted_id, evicted_score, evicted_offset = (name, block_id, score, block.num_hashed_tokens)
                    elif abs(score - evicted_score) <= 1e-09:
                        if block.num_hashed_tokens > evicted_offset:
                            best_name, evicted_id, evicted_score, evicted_offset = (name, block_id, score, block.num_hashed_tokens)
                evicted_block = self.free_table.pop(evicted_id)
                for name, block_id in candidates.items():
                    if block_id == evicted_id:
                        continue
                    block = self.free_table[block_id]
                    if name in self.MULTI_TURN_QUEUES:
                        heapq.heappush(self.priority_queue[name], (block.last_accessed, -block.num_hashed_tokens, block_id, block.content_hash))
                    elif name in self.SINGLE_TURN_QUEUES:
                        heapq.heappush(self.priority_queue[name], (-block.num_hashed_tokens, block.access_count, block.last_accessed, block_id, block.content_hash))
                    else:
                        raise ValueError(f'Unknown queue name: {name}')
            logger.debug(f'Evict block {evicted_id} from queue {best_name}')
            return (evicted_id, evicted_block.content_hash)
        raise ValueError(f"[CacheManager] No usable cache memory left!\nFree blocks: {len(self.free_table)}\nEvict-first queue: {len(self.priority_queue['evict_first'])}\nSingle-turn queue: {len(self.priority_queue['single'])}\nText queue: {len(self.priority_queue['text'])}\nFile queue: {len(self.priority_queue['file'])}\nImage queue: {len(self.priority_queue['image'])}\nSearch queue: {len(self.priority_queue['search'])}\nAgentic queue: {len(self.priority_queue['agentic'])}\n")

    def _naive_add(self, block_id: int, content_hash: int, num_hashed_tokens: int, last_accessed: float, access_count: int, task_type: TaskType, is_decode: bool):
        self.free_table[block_id] = SimpleHYBRIDlockMetaData(content_hash, num_hashed_tokens, last_accessed, access_count, task_type, is_decode)
        block = self.free_table[block_id]
        queue_name = self._select_queue_name(block)
        logger.debug(f'Evictor add block_id {block_id},  task_type {task_type},  queue_name {queue_name}')
        q = self.priority_queue[queue_name]
        if queue_name == 'evict_first':
            heapq.heappush(q, (-num_hashed_tokens, last_accessed, block_id, content_hash))
        elif queue_name in self.MULTI_TURN_QUEUES:
            heapq.heappush(q, (last_accessed, -num_hashed_tokens, block_id, content_hash))
        elif queue_name in self.SINGLE_TURN_QUEUES:
            heapq.heappush(q, (-num_hashed_tokens, access_count, last_accessed, block_id, content_hash))
        else:
            raise NotImplementedError(f'Unknown queue: {queue_name}')

    def _opt_add(self, block_id: int, content_hash: int, num_hashed_tokens: int, last_accessed: float, access_count: int, task_type: TaskType, is_decode: bool):
        next_use = self._get_next_use(content_hash)
        self.free_table[block_id] = SimpleHYBRIDlockMetaData(content_hash, num_hashed_tokens, last_accessed, access_count, task_type, is_decode, next_use)
        block = self.free_table[block_id]
        queue_name = self._select_queue_name(block)
        logger.debug(f'Evictor add block_id {block_id},  task_type {task_type},  queue_name {queue_name}')
        q = self.priority_queue[queue_name]
        if queue_name == 'evict_first':
            heapq.heappush(q, (-next_use, -num_hashed_tokens, last_accessed, block_id, content_hash))
        elif queue_name in self.MULTI_TURN_QUEUES:
            heapq.heappush(q, (-next_use, last_accessed, -num_hashed_tokens, block_id, content_hash))
        elif queue_name in self.SINGLE_TURN_QUEUES:
            heapq.heappush(q, (-next_use, -num_hashed_tokens, access_count, last_accessed, block_id, content_hash))
        else:
            raise NotImplementedError(f'Unknown queue: {queue_name}')

    def add(self, block_id: int, content_hash: int, num_hashed_tokens: int, last_accessed: float, access_count: int, task_type: TaskType, is_decode: bool):
        if self.enable_hybrid_opt:
            self._opt_add(block_id, content_hash, num_hashed_tokens, last_accessed, access_count, task_type, is_decode)
        else:
            self._naive_add(block_id, content_hash, num_hashed_tokens, last_accessed, access_count, task_type, is_decode)

    def update(self, block_id: int, last_accessed: float, task_type: TaskType, is_decode: bool):
        self.free_table[block_id].last_accessed = last_accessed
        self.free_table[block_id].access_count += 1
        self.free_table[block_id].task_type = task_type
        self.free_table[block_id].is_decode = is_decode

    def _cleanup_if_necessary(self):
        total_len = sum((len(q) for q in self.priority_queue.values()))
        if total_len > SimpleHYBRIDEvictor.CLEANUP_THRESHOLD * len(self.free_table):
            self._cleanup()

    def _cleanup(self):
        new_queues = {'evict_first': [], 'single': [], 'text': [], 'file': [], 'image': [], 'search': [], 'agentic': []}
        if self.enable_hybrid_opt:
            for block_id, block in self.free_table.items():
                queue_name = self._select_queue_name(block)
                if queue_name == 'evict_first':
                    new_queues[queue_name].append((-block.next_use, -block.num_hashed_tokens, block.last_accessed, block_id, block.content_hash))
                elif queue_name in self.MULTI_TURN_QUEUES:
                    new_queues[queue_name].append((-block.next_use, block.last_accessed, -block.num_hashed_tokens, block_id, block.content_hash))
                elif queue_name in self.SINGLE_TURN_QUEUES:
                    new_queues[queue_name].append((-block.next_use, -block.num_hashed_tokens, block.access_count, block.last_accessed, block_id, block.content_hash))
                else:
                    raise NotImplementedError(f'Unknown queue: {queue_name}')
        else:
            for block_id, block in self.free_table.items():
                queue_name = self._select_queue_name(block)
                if queue_name == 'evict_first':
                    new_queues[queue_name].append((-block.num_hashed_tokens, block.last_accessed, block_id, block.content_hash))
                elif queue_name in self.MULTI_TURN_QUEUES:
                    new_queues[queue_name].append((block.last_accessed, -block.num_hashed_tokens, block_id, block.content_hash))
                elif queue_name in self.SINGLE_TURN_QUEUES:
                    new_queues[queue_name].append((-block.num_hashed_tokens, block.access_count, block.last_accessed, block_id, block.content_hash))
                else:
                    raise NotImplementedError(f'Unknown queue: {queue_name}')
        self.priority_queue.clear()
        self.priority_queue.update(new_queues)

    def remove(self, block_id: int):
        if block_id not in self.free_table:
            raise ValueError("Attempting to remove block that's not in the evictor")
        self.free_table.pop(block_id)

    @property
    def num_blocks(self) -> int:
        return len(self.free_table)

    def update_alpha_balance(self, smooth=0.1, eps=0.001, T=0.2):
        """
        Dynamically update the priority weights (α) for different workload types
        based on online hit-token statistics.
        Args:
            smooth (float): Smoothing factor for exponential moving average. 
                            Closer to 1 → slower updates, more stability.
            eps (float): Small constant to avoid division by zero.
            T (float): Temperature factor controlling the sensitivity of balance 
                    adjustment. Smaller T → more sensitive changes.
        """
        if not hasattr(self, 'output_simulator') or self.output_simulator is None:
            raise ValueError('HYBRIDEvictor: output_simulator not set, cannot update α.')
        if not hasattr(self.output_simulator, 'tracked_hit_stats'):
            raise ValueError('output_simulator missing tracked_hit_stats.')
        hit_stats = self.output_simulator.tracked_hit_stats
        total_hit = {q: float(np.sum(hits)) for q, hits in hit_stats.items()}
        total_all = sum(total_hit.values()) + eps
        total_cache = len(self.free_table) + eps
        capacity_ratio = {q: len(self.priority_queue.get(q, [])) / total_cache for q in total_hit}
        hit_efficiency = {}
        valid_efficiency = {}
        for q in total_hit:
            hits = total_hit[q]
            cap = capacity_ratio.get(q, 0.0)
            if hits > 0 and cap > 0:
                eff = hits / total_all / (cap + eps)
                hit_efficiency[q] = eff
                valid_efficiency[q] = eff
            else:
                hit_efficiency[q] = 0.0
        if len(valid_efficiency) == 0:
            logger.warning('[AlphaBalance] All queues have zero efficiency; skip update.')
            return
        eff_values = np.array(list(valid_efficiency.values()))
        mean_eff = np.mean(eff_values) + eps
        scaled = (eff_values / mean_eff) ** (1 / T)
        mean_val = np.mean(scaled)
        std_val = np.std(scaled)
        lower = max(0.001, mean_val - 2 * std_val)
        upper = min(10.0, mean_val + 2 * std_val)
        new_alpha = {}
        valid_keys = list(valid_efficiency.keys())
        for i, q in enumerate(valid_keys):
            prev = getattr(self, f'alpha_{q}', 1.0)
            val = scaled[i]
            updated = smooth * prev + (1 - smooth) * val
            updated = float(np.clip(updated, lower, upper))
            setattr(self, f'alpha_{q}', updated)
            new_alpha[q] = updated
        for q in total_hit:
            if q not in valid_efficiency:
                new_alpha[q] = getattr(self, f'alpha_{q}', 0)
        self.alpha_balance = new_alpha
        if random.random() < 0.1:
            msg = '[AlphaBalance] Updated (hit_token-based): ' + ', '.join((f'{k}={v:.3f}' for k, v in new_alpha.items()))
            msg += ' | hit_eff=' + ', '.join((f'{k}={hit_efficiency[k]:.3f}' for k in hit_efficiency))
            msg += ' | hit_token=' + ', '.join((f'{k}={total_hit[k]:.0f}' for k in total_hit))
            logger.info(msg)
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
        GLOBAL_SIMULATOR_CONFIG = SimpleNamespace(eviction_policy='UniCache', simulator_enable_virtual_time=True, simulator_num_gpu_blocks=config.get('gpu_blocks', config.get('capacity', config.get('num_blocks', 50000))), tail_first=False, head_first=False)
        GLOBAL_ONLINE_OPT_HELPER = None
        _OUTPUT = SimpleNamespace(step_track=0, tracked_hit_stats={q: deque(maxlen=500) for q in ['single', 'text', 'file', 'image', 'search', 'agentic']})
        self.algorithm = SimpleHYBRIDEvictor()
        self.blocks = {}
        self.steps = {}
        self.block_size = config.get('block_size', 8)
        self.known_admissions = set()

    def _block(self, block_id):
        return self.blocks.setdefault(block_id, {'generation': 0, 'content_hash': None, 'depth': 0, 'active': True, 'last': -1, 'first': -1, 'count': 0, 'last_hit': -1, 'task': TaskType.DEFAULT, 'is_decode': None})

    def _reset_active(self, b, new_content=False):
        b['active'] = True
        b['last'] = -1
        b.update(count=0, task=TaskType.DEFAULT, is_decode=None)
        if new_content:
            b.update(first=-1, last_hit=-1)

    def _access(self, ids, now, step):
        task = _category(step.get('workload_class', ''), True)
        out = step.get('output_tokens_len', 0)
        decode_n = (out - 1) // self.block_size + 1 if out else 0
        for i, block_id in enumerate(ids):
            b = self._block(block_id)
            eligible = block_id in self.algorithm
            is_decode = decode_n > 0 and i >= len(ids) - decode_n
            if eligible:
                self.algorithm.update(block_id, now, task, is_decode)
            else:
                b.update(last=now, task=task, is_decode=is_decode)
                if not is_decode:
                    b['count'] += 1

    def _eligible(self, block_id, event):
        b = self._block(block_id)
        b['content_hash'] = str(event.get('content_hash', b['content_hash']))
        b['depth'] = event.get('depth', event.get('num_hashed_tokens', b['depth']))
        b['generation'] = event.get('generation', b['generation'])
        args = [block_id, b['content_hash'], b['depth']]
        args += [b['last'], b['count'], b['task'], b['is_decode']]
        self.algorithm.add(*args)
        b['active'] = False
        b['last'] = -1
        b.update(count=0, task=TaskType.DEFAULT, is_decode=None)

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
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id', event.get('seq_id'))] = event
        elif kind == 'sequence_release':
            step = event.get('last_step') or self.steps.get(event.get('sequence_id', event.get('seq_id')))
            if step:
                self._access(event['block_ids'], step.get('now', step.get('time', GLOBAL_TIMER.now)), step)
            self.steps.pop(event.get('sequence_id', event.get('seq_id')), None)
        elif kind == 'lookup_completed' and event.get('miss', not event.get('hit', True)):
            pass
        elif kind == 'prefill_accounted':
            _OUTPUT.step_track = event.get('accounting_ordinal', event.get('ordinal', _OUTPUT.step_track + 1))
            category = event.get('category', event.get('task_category', 'single'))
            _OUTPUT.tracked_hit_stats[category].append(event.get('hit_tokens', event.get('cached_prompt_tokens', 0)))
            for q, values in _OUTPUT.tracked_hit_stats.items():
                if q != category:
                    old = list(values)
                    values.clear()
                    values.extend((x * 0.95 for x in old))
        elif kind == 'block_evicted':
            pass

    def evict(self, context):
        GLOBAL_TIMER.now = context['now']
        block_id, _ = self.algorithm.evict()
        return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
