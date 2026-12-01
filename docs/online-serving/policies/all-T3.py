# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: reuse-aware LRU with queued-request demand protection.
import heapq, math
from collections import defaultdict

# Tunables
HIT_BONUS = 0.5     # extra lifetime (in units of the eviction age) per log2(1+reuses)
HIT_CAP = 8            # cap on counted reuses per content hash
DEMAND_PROTECT = True  # defer eviction of blocks needed by admitted, not yet started requests
MAX_DEFER = 4096       # max demanded blocks skipped in one decision
EMA_ALPHA = 0.01


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 16)
        self.now = 0.0
        self.blocks = {}            # block_id -> dict
        self.free = {}              # block_id -> current heap entry token
        self.heap = []
        self.tok = 0
        self.steps = {}
        self.hash_hits = defaultdict(int)   # content hash -> observed reuses (survives eviction)
        self.ghost = set()                  # evicted hashes
        self.demand = defaultdict(int)      # hash -> number of pending requests needing it
        self.req_hashes = {}                # request_id -> hashes (pending)
        self.age_ema = 0.0
        self.parked = {}                    # hash -> heap entries skipped while demanded

    # ---------------- bookkeeping ----------------
    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = {'generation': 0, 'hash': None, 'depth': 0, 'last': -1.0}
            self.blocks[block_id] = b
        return b

    def _bonus(self, h):
        if h is None:
            return 0.0
        n = self.hash_hits.get(h, 0)
        if n <= 0:
            return 0.0
        return HIT_BONUS * self.age_ema * math.log2(1 + min(n, HIT_CAP))

    def _push(self, block_id):
        b = self.blocks[block_id]
        self.tok += 1
        prio = b['last'] + self._bonus(b['hash'])
        self.free[block_id] = self.tok
        heapq.heappush(self.heap, (prio, -b['depth'], block_id, self.tok))
        if len(self.heap) > 8 * len(self.free) + 1000:
            self._rebuild()

    def _rebuild(self):
        h = []
        for bid, tok in self.free.items():
            b = self.blocks[bid]
            h.append((b['last'] + self._bonus(b['hash']), -b['depth'], bid, tok))
        heapq.heapify(h)
        self.heap = h

    def _remove(self, block_id):
        self.free.pop(block_id, None)

    def _clear_request(self, rid):
        hs = self.req_hashes.pop(rid, None)
        if hs:
            for h in hs:
                c = self.demand.get(h, 0) - 1
                if c <= 0:
                    self.demand.pop(h, None)
                    for e in self.parked.pop(h, ()):
                        if self.free.get(e[2]) == e[3]:
                            heapq.heappush(self.heap, e)
                else:
                    self.demand[h] = c

    # ---------------- events ----------------
    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.blocks.clear()
            self.free.clear()
            self.heap = []
            self.parked = {}
            self.steps.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            self._remove(block_id)
            if kind == 'block_allocated' or event.get('generation') != b['generation']:
                b['hash'] = None
                b['depth'] = 0
                b['last'] = -1.0
            b['generation'] = event.get('generation', b['generation'] + 1)
        elif kind == 'hash_binding':
            b = self._block(block_id)
            h = event.get('content_hash')
            if h is not None:
                h = str(h)
                b['hash'] = h
                if h in self.ghost:
                    # recomputing content we evicted: count as a missed reuse
                    self.ghost.discard(h)
                    self.hash_hits[h] += 1
            b['depth'] = event.get('depth', b['depth'])
        elif kind == 'block_activated':
            b = self._block(block_id)
            h = event.get('content_hash')
            if h is not None:
                b['hash'] = str(h)
            if b['hash'] is not None:
                self.hash_hits[b['hash']] += 1
            self._remove(block_id)
        elif kind == 'eligibility_changed':
            b = self._block(block_id)
            if event.get('eligible', True):
                if event.get('content_hash') is not None:
                    b['hash'] = str(event['content_hash'])
                b['depth'] = event.get('depth', b['depth'])
                b['generation'] = event.get('generation', b['generation'])
                self._push(block_id)
            else:
                self._remove(block_id)
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
            rid = event.get('request_id')
            if rid is not None and rid in self.req_hashes:
                self._clear_request(rid)
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            if step:
                t = step.get('now', step.get('time', self.now))
                for bid in event.get('block_ids') or ():
                    b = self._block(bid)
                    b['last'] = t
                    if bid in self.free:
                        self._push(bid)
            self.steps.pop(sid, None)
        elif kind == 'request_admitted':
            if DEMAND_PROTECT:
                rid = event.get('request_id')
                hs = [str(h) for h in (event.get('prefix_hashes') or ())]
                if rid is not None and hs and rid not in self.req_hashes:
                    self.req_hashes[rid] = hs
                    for h in hs:
                        self.demand[h] += 1
        elif kind == 'request_finished':
            self._clear_request(event.get('request_id'))
        elif kind == 'block_evicted':
            h = event.get('content_hash')
            if h is not None:
                self.ghost.add(str(h))
                if len(self.ghost) > 2000000:
                    self.ghost.clear()

    # ---------------- decision ----------------
    def _pop_valid(self):
        while self.heap:
            prio, nd, bid, tok = heapq.heappop(self.heap)
            if self.free.get(bid) == tok:
                return prio, nd, bid, tok
        return None

    def evict(self, context):
        self.now = context['now']
        choice = None
        while True:
            e = self._pop_valid()
            if e is None:
                break
            bid = e[2]
            h = self.blocks[bid]['hash']
            if DEMAND_PROTECT and h is not None and h in self.demand:
                self.parked.setdefault(h, []).append(e)
                continue
            choice = e
            break
        if choice is None:
            # everything left is demanded: evict ignoring demand
            self.parked = {}
            self._rebuild()
            choice = self._pop_valid()
        bid = choice[2]
        b = self.blocks[bid]
        self.free.pop(bid, None)
        if b['last'] >= 0:
            age = self.now - b['last']
            self.age_ema = age if self.age_ema == 0 else (1 - EMA_ALPHA) * self.age_ema + EMA_ALPHA * age
        return {'block_id': bid, 'generation': b['generation']}
