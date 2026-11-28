# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: LRU-ordered buckets scored by an empirical, age-conditioned
# reuse probability, plus queued-demand protection. No simulator imports.
import heapq, math, re
from collections import defaultdict
import numpy as np

BASELINE = 'LRU'


_ID = re.compile(r'[0-9a-fA-F]{8,}|\d+')
_SEEN = {}
MAX_CLASSES = 16


def _category(key):
    key = key or ''
    if key.startswith(('ShareGPT-multi-turn', 'text_ShareGPT-multi-turn')):
        return 'text'
    for prefix in ('image_', 'search_', 'file_'):
        if key.startswith(prefix + 'ShareGPT-multi-turn'):
            return prefix[:-1]
    if key.startswith('alfred_'):
        return 'agentic'
    # Dataset name with request/session identifiers removed; bounded fan-out.
    name = _ID.sub('', key).strip('_-:/. ')
    cls = _SEEN.get(name)
    if cls is None:
        cls = 'single:' + name if len(_SEEN) < MAX_CLASSES else 'single'
        _SEEN[name] = cls
    return cls


class Policy:
    CACHE_MODE = 'prefix'

    MAX_REUSE = 8
    SINGLE = False          # True -> plain LRU (one bucket)
    PROTECT = True          # defer hashes demanded by admitted, unserved requests
    REFIT = 5.0             # seconds of virtual time between refits
    AGES = np.concatenate([[0.0], np.geomspace(0.25, 8192.0, 40)])
    MODE = 'window'       # 'window': P(reuse in next W); 'gittins': hazard index
    PRIOR_N = 8.0        # pseudo-counts towards the pooled estimate
    MIN_W = 1.0
    W_SCALE = 0.3
    DEPTH_TIERS = ()  # token depth thresholds for bucket tiers

    def __init__(self, config):
        self.config = config
        _SEEN.clear()
        self.block_size = config.get('block_size', 8)
        self.now = 0.0
        self.blocks = {}
        self.eligible = set()
        self.heaps = defaultdict(list)       # bucket -> [(last, -depth, block_id, ver)]
        self.ver = 0
        self.steps = {}
        # hash -> [last_time, bucket, open, episode_index, nreuse]
        self.hist = {}
        self.block_cls = {}
        # Episodes per bucket: start times and reuse intervals (inf = not yet).
        self.ep_start = defaultdict(list)
        self.ep_int = defaultdict(list)
        self.table = {}
        self.last_fit = -1e18
        self.turnover = 30.0
        # Queued demand from admitted requests.
        self.demand = defaultdict(int)
        self.req_hashes = {}
        self.ord_req = {}
        self.deferred = defaultdict(list)

    # ------------------------------------------------------------------ helpers
    def _blk(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = {'gen': 0, 'hash': None, 'depth': 0, 'last': None, 'ver': -1}
            self.blocks[block_id] = b
        return b

    def _bucket_of(self, h, block_id):
        if self.SINGLE:
            return ('all', 0, 0, 0)
        rec = self.hist.get(h) if h is not None else None
        if rec is not None:
            return rec[1]
        return (self.block_cls.get(block_id, 'default'), 0, 0,
                self._tier(self.blocks[block_id]['depth']))

    def _tier(self, depth):
        t = 0
        for lim in self.DEPTH_TIERS:
            if (depth or 0) > lim:
                t += 1
        return t

    def _push(self, block_id):
        b = self.blocks[block_id]
        self.ver += 1
        b['ver'] = self.ver
        last = b['last'] if b['last'] is not None else self.now
        heapq.heappush(self.heaps[self._bucket_of(b['hash'], block_id)],
                       (last, -b['depth'], block_id, self.ver))

    def _make_eligible(self, block_id, event):
        b = self._blk(block_id)
        if event.get('content_hash') is not None:
            b['hash'] = str(event['content_hash'])
        if event.get('depth') is not None:
            b['depth'] = event['depth']
        if event.get('generation') is not None:
            b['gen'] = event['generation']
        self.eligible.add(block_id)
        self._push(block_id)

    def _make_ineligible(self, block_id):
        self.eligible.discard(block_id)
        b = self.blocks.get(block_id)
        if b is not None:
            b['ver'] = -1

    def _reuse(self, h):
        rec = self.hist.get(h)
        if rec is None or not rec[2]:
            return
        self.ep_int[rec[1]][rec[3]] = max(self.now - rec[0], 0.0)
        rec[2] = False
        rec[4] += 1

    def _episode(self, h, block_id, t, dec):
        rec = self.hist.get(h)
        if rec is None:
            rec = [t, None, False, 0, 0]
            self.hist[h] = rec
        elif rec[2]:
            self._reuse(h)
        bk = (self.block_cls.get(block_id, 'default'), min(rec[4], self.MAX_REUSE), dec,
              self._tier(self.blocks[block_id]['depth']))
        rec[0], rec[1], rec[2], rec[3] = t, bk, True, len(self.ep_start[bk])
        self.ep_start[bk].append(t)
        self.ep_int[bk].append(math.inf)

    def _counts(self, st, iv, W):
        ages = self.AGES
        n = np.zeros(len(ages))
        d = np.zeros(len(ages))
        if len(st) == 0:
            return n, d
        order = np.argsort(st)
        st, iv = st[order], iv[order]
        for k, a in enumerate(ages):
            m = np.searchsorted(st, self.now - a - W, side='left')
            if m == 0:
                break
            x = iv[:m]
            alive = x > a
            d[k] = alive.sum()
            n[k] = (alive & (x <= a + W)).sum()
        return n, d

    def _hazard_counts(self, st, iv):
        # Discrete reuse hazard per age bin [A_k, A_k+1), from episodes that
        # were observable through the whole bin.
        ages = self.AGES
        K = len(ages) - 1
        n = np.zeros(K)
        d = np.zeros(K)
        if len(st) == 0:
            return n, d
        order = np.argsort(st)
        st, iv = st[order], iv[order]
        for k in range(K):
            m = np.searchsorted(st, self.now - ages[k + 1], side='left')
            if m == 0:
                break
            x = iv[:m]
            alive = x >= ages[k]
            d[k] = alive.sum()
            n[k] = (alive & (x < ages[k + 1])).sum()
        return n, d

    def _gittins(self, h):
        # index_k = max_j P(reuse in bins k..j) / E[occupancy over bins k..j]
        w = np.diff(self.AGES)
        K = len(h)
        idx = np.zeros(K + 1)
        for k in range(K):
            S, P, E, best = 1.0, 0.0, 0.0, 0.0
            for j in range(k, K):
                E += S * w[j] * (1.0 - 0.5 * h[j])
                P += S * h[j]
                S *= 1.0 - h[j]
                if E > 0 and P / E > best:
                    best = P / E
                if S < 1e-4:
                    break
            idx[k] = best
        # Non-increasing in age: consistent with per-bucket LRU heaps and chains.
        return np.maximum.accumulate(idx[::-1])[::-1]

    def _refit(self):
        self.last_fit = self.now
        if self.MODE == 'gittins':
            raw = {}
            K = len(self.AGES) - 1
            tot_n, tot_d = np.zeros(K), np.zeros(K)
            for bk, st in self.ep_start.items():
                n, d = self._hazard_counts(np.asarray(st), np.asarray(self.ep_int[bk]))
                raw[bk] = (n, d)
                tot_n += n
                tot_d += d
            ph = (tot_n + 0.01) / (tot_d + 1.0)
            pooled = self._gittins(ph)
            table = {bk: self._gittins((n + self.PRIOR_N * ph) / (d + self.PRIOR_N))
                     for bk, (n, d) in raw.items()}
            self._finish_table(table, pooled)
            return
        W = max(self.W_SCALE * self.turnover, self.MIN_W)
        raw = {}
        tot_n = np.zeros(len(self.AGES))
        tot_d = np.zeros(len(self.AGES))
        for bk, st in self.ep_start.items():
            n, d = self._counts(np.asarray(st), np.asarray(self.ep_int[bk]), W)
            raw[bk] = (n, d)
            tot_n += n
            tot_d += d
        pooled = (tot_n + 0.5) / (tot_d + 1.0)
        table = {}
        for bk, (n, d) in raw.items():
            table[bk] = (n + self.PRIOR_N * pooled) / (d + self.PRIOR_N)
        self._finish_table(table, pooled)

    def _finish_table(self, table, pooled):
        # Ancestors have higher reuse counts, are prompt rather than decode and
        # are shallower than their descendants. Make the value monotone along
        # all three axes so a chain's tail is never kept while its head goes.
        # Cells are visited descendants-first; each takes the max of its
        # descendant-side neighbours.
        T = len(self.DEPTH_TIERS)
        for cls in {bk[0] for bk in table}:
            for r in range(self.MAX_REUSE + 1):
                for dec in (1, 0):
                    for tier in range(T, -1, -1):
                        cur = table.get((cls, r, dec, tier))
                        for nb in ((cls, r - 1, dec, tier), (cls, r, 1, tier) if dec == 0 else None,
                                   (cls, r, dec, tier + 1)):
                            v = table.get(nb) if nb is not None else None
                            if v is not None:
                                cur = v if cur is None else np.maximum(cur, v)
                        if cur is not None:
                            table[(cls, r, dec, tier)] = cur
        self.pooled = pooled
        self.table = table

    def _score(self, bk, last):
        tab = self.table.get(bk)
        if tab is None:
            tab = getattr(self, 'pooled', None)
            if tab is None:
                return 0.0
        a = self.now - last
        k = int(np.searchsorted(self.AGES, a, side='right')) - 1
        return float(tab[max(k, 0)])

    def _release_demand(self, rid):
        hs = self.req_hashes.pop(rid, None)
        if not hs:
            return
        for h in hs:
            n = self.demand.get(h, 0) - 1
            if n <= 0:
                self.demand.pop(h, None)
                for block_id in self.deferred.pop(h, ()):
                    b = self.blocks.get(block_id)
                    if block_id in self.eligible and b is not None and b['hash'] == h:
                        self._push(block_id)
            else:
                self.demand[h] = n

    # ------------------------------------------------------------------ events
    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.blocks.clear()
            self.eligible.clear()
            self.heaps.clear()
            self.steps.clear()
            self.deferred.clear()
            self.block_cls.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._blk(block_id)
            gen = event.get('generation')
            if kind == 'block_allocated' or gen != b['gen']:
                b['hash'] = None
                b['depth'] = 0
                b['last'] = None
            if gen is not None:
                b['gen'] = gen
            self._make_ineligible(block_id)
        elif kind == 'hash_binding':
            b = self._blk(block_id)
            if event.get('content_hash') is not None:
                h = str(event['content_hash'])
                b['hash'] = h
                self._reuse(h)
            if event.get('depth') is not None:
                b['depth'] = event['depth']
        elif kind == 'block_activated':
            b = self._blk(block_id)
            if event.get('content_hash') is not None:
                b['hash'] = str(event['content_hash'])
            if b['hash'] is not None:
                self._reuse(b['hash'])
            self._make_ineligible(block_id)
        elif kind == 'eligibility_changed':
            if event.get('eligible', True):
                self._make_eligible(block_id, event)
            else:
                self._make_ineligible(block_id)
        elif kind == 'block_evicted':
            self._make_ineligible(block_id)
        elif kind == 'sequence_step':
            sid = event.get('sequence_id')
            self.steps[sid] = event
            rid = event.get('request_id')
            if rid is not None and rid in self.req_hashes and not event.get('is_prefill', True):
                self._release_demand(rid)
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid) or {}
            self.steps.pop(sid, None)
            t = step.get('now', step.get('time', self.now))
            cls = _category(step.get('workload_class', ''))
            plen = step.get('prompt_tokens_len')
            n_prompt = plen // self.block_size if plen is not None else math.inf
            for i, bid in enumerate(event.get('block_ids') or ()):
                b = self._blk(bid)
                self.block_cls[bid] = cls
                b['last'] = t
                if b['hash'] is not None:
                    self._episode(b['hash'], bid, t, 1 if i >= n_prompt else 0)
                if bid in self.eligible:
                    self._push(bid)
        elif kind == 'request_admitted':
            rid = event.get('request_id')
            hs = [str(h) for h in (event.get('prefix_hashes') or ())]
            if rid is not None and hs and rid not in self.req_hashes:
                self.req_hashes[rid] = hs
                for h in hs:
                    self.demand[h] += 1
                if event.get('ordinal') is not None:
                    self.ord_req[event['ordinal']] = rid
        elif kind == 'prefill_accounted':
            rid = self.ord_req.pop(event.get('ordinal'), None)
            if rid is not None:
                self._release_demand(rid)
        elif kind == 'request_finished':
            rid = event.get('request_id')
            if rid is not None:
                self._release_demand(rid)

    # ------------------------------------------------------------------ evict
    def evict(self, context):
        self.now = context.get('now', self.now)
        if not self.SINGLE and self.now - self.last_fit >= self.REFIT:
            self._refit()
        while True:
            best = None
            best_bk = None
            empty = []
            for bk, heap in self.heaps.items():
                while heap:
                    last, nd, bid, ver = heap[0]
                    b = self.blocks.get(bid)
                    if b is None or b['ver'] != ver or bid not in self.eligible:
                        heapq.heappop(heap)
                        continue
                    break
                if not heap:
                    empty.append(bk)
                    continue
                s = 0.0 if self.SINGLE else self._score(bk, heap[0][0])
                key = (s, heap[0][0], heap[0][1])
                if best is None or key < best:
                    best, best_bk = key, bk
            for bk in empty:
                del self.heaps[bk]
            if best_bk is None:
                break
            last, nd, bid, ver = heapq.heappop(self.heaps[best_bk])
            b = self.blocks[bid]
            h = b['hash']
            if self.PROTECT and h is not None and self.demand.get(h, 0) > 0:
                self.deferred[h].append(bid)
                b['ver'] = -2
                continue
            b['ver'] = -1
            self.eligible.discard(bid)
            self.turnover += 0.001 * (max(self.now - last, 0.0) - self.turnover)
            return {'block_id': bid, 'generation': b['gen']}
        victim = None
        for h, lst in self.deferred.items():
            for bid in lst:
                b = self.blocks.get(bid)
                if bid in self.eligible and b is not None and b['hash'] == h:
                    key = (self.demand.get(h, 0), -b['depth'])
                    if victim is None or key < victim[0]:
                        victim = (key, bid, h)
        if victim is None:
            bid = next(iter(self.eligible))
        else:
            bid = victim[1]
            self.deferred[victim[2]].remove(bid)
        b = self._blk(bid)
        self.eligible.discard(bid)
        b['ver'] = -1
        return {'block_id': bid, 'generation': b['gen']}
