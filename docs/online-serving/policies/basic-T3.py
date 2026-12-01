# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: scored LRU with decode demotion and reuse protection.
import heapq
from collections import OrderedDict

BASELINE = 'LRU'


class ScoreEvictor:
    """Evicts the eligible block with the lowest score; ties go to the
    deepest block (tail of a chain first). Lazy heap with score validation."""

    def __init__(self):
        self.free_table = {}  # block_id -> (score, depth)
        self.heap = []

    def __contains__(self, block_id):
        return block_id in self.free_table

    def __len__(self):
        return len(self.free_table)

    def add(self, block_id, score, depth):
        self.free_table[block_id] = (score, depth)
        heapq.heappush(self.heap, (score, -depth, block_id))
        if len(self.heap) > 8 * len(self.free_table) + 1000:
            self.heap = [(s, -d, b) for b, (s, d) in self.free_table.items()]
            heapq.heapify(self.heap)

    def remove(self, block_id):
        self.free_table.pop(block_id, None)

    def evict(self):
        while self.heap:
            score, nd, block_id = heapq.heappop(self.heap)
            cur = self.free_table.get(block_id)
            if cur is not None and cur[0] == score and cur[1] == -nd:
                del self.free_table[block_id]
                return block_id
        raise ValueError('No usable cache memory left')


class Policy:
    CACHE_MODE = 'prefix'

    # Tunables
    DECODE_DEMOTE = True       # evict generated-token blocks before prompt blocks
    DECODE_REUSE_LIMIT = 0.02  # disable demotion if decode blocks are actually reused
    REUSE_BONUS = 0.0          # fraction of residency time added per extra reuse
    REUSE_CAP = 2
    DEMAND_PROTECT = True      # keep blocks needed by admitted, not yet started requests
    PREEMPT_PROTECT = True     # keep prompt blocks of preempted (unfinished) requests
    LONG_PEN = -0.5            # age penalty (x residency) for very long requests' blocks
    LONG_RATIO = 2.0

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 16)
        self.algorithm = ScoreEvictor()
        self.blocks = {}
        self.steps = {}
        self.now = 0.0
        self.decode_hashes = OrderedDict()
        self.decode_marked = 0
        self.decode_hits = 0
        self.resid = None  # EWMA of block age at eviction
        self.demand = {}        # content_hash -> number of waiting requests needing it
        self.pending = {}       # request_id -> prefix hashes
        self.hash_block = {}    # content_hash -> resident block_id
        self.finished = set()
        self.plen_n = 0
        self.plen_sum = 0.0

    def _rescore(self, h):
        block_id = self.hash_block.get(h)
        if block_id is not None and block_id in self.algorithm:
            b = self.blocks[block_id]
            if b['content_hash'] == h:
                self.algorithm.add(block_id, self._score(b), b['depth'])

    def _admit(self, rid, hashes):
        hs = [str(h) for h in hashes or []]
        if rid in self.pending:
            self._start(rid)
        self.pending[rid] = hs
        for h in hs:
            n = self.demand.get(h, 0) + 1
            self.demand[h] = n
            if n == 1:
                self._rescore(h)

    def _start(self, rid):
        hs = self.pending.pop(rid, None)
        if not hs:
            return
        for h in hs:
            n = self.demand.get(h, 0) - 1
            if n <= 0:
                self.demand.pop(h, None)
                self._rescore(h)
            else:
                self.demand[h] = n

    def _bind(self, block_id, b):
        h = b['content_hash']
        if h is not None:
            self.hash_block[h] = block_id

    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = {'generation': 0, 'content_hash': None, 'depth': 0, 'last': -1.0,
                 'count': 0, 'decode': False}
            self.blocks[block_id] = b
        return b

    def _new_content(self, b):
        b.update(content_hash=None, depth=0, last=-1.0, count=0, decode=False)

    def _demote_decode(self):
        if not self.DECODE_DEMOTE:
            return False
        return self.decode_hits <= self.DECODE_REUSE_LIMIT * max(50, self.decode_marked)

    def _score(self, b):
        last = b['last']
        if self.DEMAND_PROTECT and self.demand.get(b['content_hash']):
            return 1e9 + last
        if b['decode'] and self._demote_decode():
            return last - 1e9
        if self.REUSE_BONUS and self.resid and b['count'] > 1:
            last += self.REUSE_BONUS * self.resid * min(b['count'] - 1, self.REUSE_CAP)
        return last

    def _access(self, ids, now, step):
        plen = step.get('prompt_tokens_len', 0) or 0
        full_prompt = plen // self.block_size
        self.plen_n += 1
        self.plen_sum += plen
        mean = self.plen_sum / self.plen_n
        bonus = 0.0
        if self.LONG_PEN and self.resid and self.plen_n >= 10 and plen > self.LONG_RATIO * mean:
            bonus = -self.LONG_PEN * self.resid
        for i, block_id in enumerate(ids):
            b = self._block(block_id)
            b['last'] = now + bonus
            b['count'] += 1
            dec = i >= full_prompt
            if dec and not b['decode'] and b['content_hash'] is not None:
                self._mark_decode(b['content_hash'])
            b['decode'] = dec
            if block_id in self.algorithm:
                self.algorithm.add(block_id, self._score(b), b['depth'])

    def _mark_decode(self, h):
        self.decode_marked += 1
        self.decode_hashes[h] = True
        if len(self.decode_hashes) > 200000:
            self.decode_hashes.popitem(last=False)

    def _hit_hash(self, h):
        if h is not None and self.decode_hashes.pop(str(h), None):
            self.decode_hits += 1

    def _eligible(self, block_id, event):
        b = self._block(block_id)
        if event.get('content_hash') is not None:
            b['content_hash'] = str(event['content_hash'])
        b['depth'] = event.get('depth', b['depth'])
        b['generation'] = event.get('generation', b['generation'])
        if b['last'] < 0:
            b['last'] = self.now
        self._bind(block_id, b)
        self.algorithm.add(block_id, self._score(b), b['depth'])

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.algorithm = ScoreEvictor()
            self.blocks.clear()
            self.steps.clear()
            self.hash_block.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            gen = event.get('generation')
            if kind == 'block_allocated' or (gen is not None and gen != b['generation']):
                self._new_content(b)
            b['generation'] = gen if gen is not None else b['generation'] + 1
            self.algorithm.remove(block_id)
        elif kind == 'hash_binding':
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b['content_hash'] = str(event['content_hash'])
            b['depth'] = event.get('depth', b['depth'])
            self._bind(block_id, b)
        elif kind == 'block_activated':
            self._hit_hash(event.get('content_hash'))
            self.algorithm.remove(block_id)
        elif kind == 'eligibility_changed':
            if event.get('eligible', True):
                self._eligible(block_id, event)
            else:
                self.algorithm.remove(block_id)
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
            rid = event.get('request_id')
            if rid in self.pending:
                self._start(rid)
        elif kind == 'request_admitted':
            self._admit(event.get('request_id'), event.get('prefix_hashes'))
        elif kind == 'request_finished':
            self.finished.add(event.get('request_id'))
            self._start(event.get('request_id'))
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            if step:
                ids = event.get('block_ids') or []
                self._access(ids, step.get('now', self.now), step)
                rid = step.get('request_id')
                if self.PREEMPT_PROTECT and rid is not None and rid not in self.finished:
                    # Released before finishing: preempted, will resume soon.
                    plen = step.get('prompt_tokens_len', 0) or 0
                    hs = [self.blocks[i]['content_hash'] for i in ids[:plen // self.block_size]
                          if self.blocks[i]['content_hash'] is not None]
                    self._admit(rid, hs)
            self.steps.pop(sid, None)

    def evict(self, context):
        self.now = context.get('now', self.now)
        block_id = self.algorithm.evict()
        b = self.blocks[block_id]
        if b['last'] >= 0 and not b['decode']:
            age = max(0.0, self.now - b['last'])
            self.resid = age if self.resid is None else 0.98 * self.resid + 0.02 * age
        return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
