# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: recency + reuse-frequency bonus (ghost history), no simulator imports.
import heapq, math
from collections import deque

BASELINE = 'LRU'

# Tunables
FREQ_SCALE = 3.0     # bonus per doubling of access count, in units of the median observed reuse gap
FREQ_CAP = 63       # max extra accesses credited
GAP_WINDOW = 4000    # recent reuse gaps used for the median
DEFAULT_GAP = 30.0   # virtual seconds before enough gaps are observed


class ScoredEvictor:
    """Lowest priority evicted first; ties evict the deepest block (tail-first)."""

    def __init__(self):
        self.free_table = {}
        self.heap = []

    def __contains__(self, block_id):
        return block_id in self.free_table

    def push(self, block_id, prio, depth):
        self.free_table[block_id] = prio
        heapq.heappush(self.heap, (prio, -depth, block_id))
        if len(self.heap) > 8 * len(self.free_table) + 1000:
            self.heap = [e for e in self.heap if self.free_table.get(e[2]) == e[0]]
            heapq.heapify(self.heap)

    def evict(self):
        while self.heap:
            prio, _, block_id = heapq.heappop(self.heap)
            if self.free_table.get(block_id) == prio:
                del self.free_table[block_id]
                return block_id
        raise ValueError('No usable cache memory left')

    def remove(self, block_id):
        self.free_table.pop(block_id, None)


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 16)
        self.algorithm = ScoredEvictor()
        self.blocks = {}
        self.steps = {}
        self.now = 0.0
        # Workload history kept across cache resets (ghost identities).
        self.hcount = {}
        self.hlast = {}
        self.gaps = deque(maxlen=GAP_WINDOW)
        self.gap_est = DEFAULT_GAP
        self.n_gap_updates = 0

    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = self.blocks[block_id] = {'generation': 0, 'content_hash': None, 'depth': 0, 'last': -1.0}
        return b

    def _prio(self, b):
        h = b['content_hash']
        c = self.hcount.get(h, 1) if h is not None else 1
        extra = math.log2(1 + min(c - 1, FREQ_CAP))
        return b['last'] + FREQ_SCALE * self.gap_est * extra

    def _refresh_gap(self):
        self.n_gap_updates += 1
        if self.n_gap_updates % 256 == 0 and len(self.gaps) >= 50:
            s = sorted(self.gaps)
            self.gap_est = max(s[len(s) // 2], 1e-3)

    def _access(self, ids, now):
        seen = set()
        for block_id in ids:
            b = self._block(block_id)
            h = b['content_hash']
            if h is not None and h not in seen:
                seen.add(h)
                self.hcount[h] = self.hcount.get(h, 0) + 1
                prev = self.hlast.get(h)
                if prev is not None and now > prev:
                    self.gaps.append(now - prev)
                    self._refresh_gap()
                self.hlast[h] = now
            b['last'] = now
            if block_id in self.algorithm:
                self.algorithm.push(block_id, self._prio(b), b['depth'])

    def _eligible(self, block_id, event):
        b = self._block(block_id)
        if event.get('content_hash') is not None:
            b['content_hash'] = str(event['content_hash'])
        b['depth'] = event.get('depth', b['depth'])
        b['generation'] = event.get('generation', b['generation'])
        if b['last'] < 0:
            b['last'] = self.now
        self.algorithm.push(block_id, self._prio(b), b['depth'])

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.algorithm = ScoredEvictor()
            self.blocks.clear()
            self.steps.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            self.algorithm.remove(block_id)
            b['generation'] = event.get('generation', b['generation'] + 1)
            b['content_hash'] = None
            b['depth'] = 0
            b['last'] = -1.0
        elif kind == 'hash_binding':
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b['content_hash'] = str(event['content_hash'])
            b['depth'] = event.get('depth', b['depth'])
        elif kind == 'block_activated':
            self.algorithm.remove(block_id)
        elif kind == 'eligibility_changed':
            if event.get('eligible', True):
                self._eligible(block_id, event)
            else:
                self.algorithm.remove(block_id)
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            now = step.get('now', step.get('time', self.now)) if step else self.now
            self._access(event.get('block_ids') or [], now)
            self.steps.pop(sid, None)

    def evict(self, context):
        self.now = context['now']
        block_id = self.algorithm.evict()
        return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
