# SPDX-License-Identifier: Apache-2.0
# Standalone v2 policy: class-aware reuse-probability eviction; no simulator imports.
import heapq
from bisect import bisect_right
from collections import OrderedDict
import numpy as np


def _category(key):
    if key.startswith(('ShareGPT-multi-turn', 'text_ShareGPT-multi-turn')):
        return 'text'
    for prefix in ('image_', 'search_', 'file_'):
        if key.startswith(prefix + 'ShareGPT-multi-turn'):
            return prefix[:-1]
    if key.startswith('alfred_'):
        return 'agentic'
    if key.startswith(('apps_', 'mind2web_')):
        return 'random'
    return 'single'


# Log-spaced histogram of reuse gaps (seconds).
_EDGES = np.logspace(-3, 6, 361)
_EDGES_L = _EDGES.tolist()


class _Stats:
    """Per-class reuse statistics: trials (block releases) and observed reuse gaps."""
    __slots__ = ('n', 'hist', 'hsum', 'cum', 'cumg', 'dirty')

    def __init__(self):
        self.n = 0.0
        self.hist = np.zeros(len(_EDGES) + 1)
        self.hsum = np.zeros(len(_EDGES) + 1)
        self.cum = [0.0] * (len(_EDGES) + 1)
        self.cumg = [0.0] * (len(_EDGES) + 1)
        self.dirty = 0

    def add_gap(self, gap):
        i = bisect_right(_EDGES_L, gap)
        self.hist[i] += 1
        self.hsum[i] += gap
        self.dirty += 1

    def refresh(self):
        if self.dirty:
            self.cum = np.cumsum(self.hist).tolist()
            self.cumg = np.cumsum(self.hsum).tolist()
            self.dirty = 0

    def F(self, x):
        return self.cum[bisect_right(_EDGES_L, x)]

    def rate(self, a, H):
        """(expected reuses within (a, a+H], expected residency seconds) per surviving trial, raw counts."""
        i = bisect_right(_EDGES_L, a)
        j = bisect_right(_EDGES_L, a + H)
        Fa, Fb = self.cum[i], self.cum[j]
        hits = Fb - Fa
        resid = (self.cumg[j] - self.cumg[i]) - a * hits + max(0.0, self.n - Fb) * H
        return hits, max(0.0, self.n - Fa), max(0.0, resid)


class Policy:
    CACHE_MODE = 'prefix'
    PRIOR = 20.0
    FREQ_MAX = 0
    VALUE = 'rate'
    PROTECT_FRAC = 0.8
    FINE_CLASS = False
    HMULT = 0.25
    FINE_MAX = 48

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 8)
        cap = config.get('capacity', config.get('gpu_blocks', 50000))
        self.ghost_cap = 4 * cap
        self.blocks = {}
        self.steps = {}
        self.eligible = {}            # block_id -> (cls, last, generation)
        self.heaps = {}               # cls -> heap of (last, -depth, block_id, generation)
        self.stats = {}
        self.glob = _Stats()
        self.ghost = OrderedDict()    # content_hash -> (cls, last, freq)
        self.pending_freq = {}        # ghost-hit hash -> restored reuse count
        self.horizon = 60.0
        self.now = 0.0
        self.demand = {}              # content_hash -> number of admitted, not-yet-prefilled requests
        self.req_hashes = {}          # request_id -> prefix hashes
        self.protected = {}           # block_id -> content_hash (eligible but demanded)
        self.prot_by_hash = {}
        self.prot_cap = int(self.PROTECT_FRAC * cap)
        self.cat_cache = {}
        self.fine_seen = set()

    # ---------- bookkeeping ----------
    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = self.blocks[block_id] = {'generation': 0, 'content_hash': None, 'depth': 0,
                                         'last': -1.0, 'cls': 'unknown', 'trial': None, 'freq': 0}
        return b

    def _st(self, cls):
        s = self.stats.get(cls)
        if s is None:
            s = self.stats[cls] = _Stats()
        return s

    def _push(self, block_id, b):
        cls = b['cls']
        h = self.heaps.get(cls)
        if h is None:
            h = self.heaps[cls] = []
        heapq.heappush(h, (b['last'], -b['depth'], block_id, b['generation']))
        self.eligible[block_id] = (cls, b['last'], b['generation'])
        if len(h) > 4 * len(self.eligible) + 1000:
            self._rebuild()

    def _rebuild(self):
        heaps = {}
        for bid, (cls, last, gen) in self.eligible.items():
            heaps.setdefault(cls, []).append((last, -self.blocks[bid]['depth'], bid, gen))
        for h in heaps.values():
            heapq.heapify(h)
        self.heaps = heaps

    def _open_trial(self, b):
        self._close_trial(b, None)
        b['trial'] = b['cls']
        self._st(b['cls']).n += 1
        self.glob.n += 1

    def _close_trial(self, b, gap):
        cls = b['trial']
        if cls is None:
            return
        b['trial'] = None
        if gap is not None:
            self._st(cls).add_gap(gap)
            self.glob.add_gap(gap)

    def _cat(self, key):
        c = self.cat_cache.get(key)
        if c is None:
            if self.FINE_CLASS:
                c = ''.join(ch for ch in key if not ch.isdigit())[:48]
                if c not in self.fine_seen:
                    if len(self.fine_seen) >= self.FINE_MAX:
                        c = _category(key)
                    else:
                        self.fine_seen.add(c)
            else:
                c = _category(key)
            self.cat_cache[key] = c
        return c

    def _release_demand(self, rid):
        hs = self.req_hashes.pop(rid, None)
        if not hs:
            return
        d = self.demand
        for h in hs:
            c = d.get(h, 0) - 1
            if c > 0:
                d[h] = c
                continue
            d.pop(h, None)
            bid = self.prot_by_hash.pop(h, None)
            if bid is not None:
                self._unprotect(bid)

    def _unprotect(self, bid):
        if self.protected.pop(bid, None) is None:
            return
        e = self.eligible.get(bid)
        b = self.blocks.get(bid)
        if e is not None and b is not None and e[2] == b['generation']:
            heapq.heappush(self.heaps.setdefault(e[0], []), (e[1], -b['depth'], bid, e[2]))

    def _remove_eligible(self, block_id):
        self.eligible.pop(block_id, None)
        ch = self.protected.pop(block_id, None)
        if ch is not None and self.prot_by_hash.get(ch) == block_id:
            del self.prot_by_hash[ch]

    def _access(self, ids, now, step):
        cat = self._cat(step.get('workload_class', '') or '')
        out = step.get('output_tokens_len', 0) or 0
        decode_n = (out - 1) // self.block_size + 1 if out else 0
        n = len(ids)
        for i, block_id in enumerate(ids):
            b = self._block(block_id)
            cls = cat + ('/d' if decode_n > 0 and i >= n - decode_n else '/p') + str(min(b['freq'], self.FREQ_MAX))
            b['last'] = now
            if block_id in self.eligible:
                # re-label the open trial to the final class
                if b['trial'] is not None and b['trial'] != cls:
                    self._st(b['trial']).n -= 1
                    self._st(cls).n += 1
                    b['trial'] = cls
                b['cls'] = cls
                self._push(block_id, b)
            else:
                b['cls'] = cls

    def on_event(self, event):
        now = event.get('time', event.get('now', self.now))
        if now is not None:
            self.now = now
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self.blocks.clear()
            self.steps.clear()
            self.eligible.clear()
            self.heaps.clear()
            self.ghost.clear()
            self.protected.clear()
            self.prot_by_hash.clear()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            self._remove_eligible(block_id)
            if kind == 'block_allocated' or event.get('generation') != b['generation']:
                b.update(last=-1.0, cls='unknown', trial=None, freq=0)
            b['generation'] = event.get('generation', b['generation'] + 1)
        elif kind == 'hash_binding':
            b = self._block(block_id)
            if event.get('content_hash') is not None:
                b['content_hash'] = str(event['content_hash'])
                f = self.pending_freq.pop(b['content_hash'], None)
                if f is not None:
                    b['freq'] = f
            b['depth'] = event.get('depth', b['depth'])
        elif kind == 'block_activated':
            b = self._block(block_id)
            b['freq'] += 1
            if event.get('refcount', 1) == 1 and block_id in self.eligible:
                if b['last'] >= 0:
                    self._close_trial(b, max(0.0, self.now - b['last']))
                b['trial'] = None
                self._remove_eligible(block_id)
        elif kind == 'eligibility_changed':
            b = self._block(block_id)
            if event.get('eligible', True):
                if event.get('content_hash') is not None:
                    b['content_hash'] = str(event['content_hash'])
                b['depth'] = event.get('depth', b['depth'])
                b['generation'] = event.get('generation', b['generation'])
                if b['last'] < 0:
                    b['last'] = self.now
                self._open_trial(b)
                self._push(block_id, b)
            else:
                self._remove_eligible(block_id)
        elif kind == 'request_admitted':
            rid = event.get('request_id')
            hs = [str(h) for h in (event.get('prefix_hashes') or [])]
            if rid is not None and hs and rid not in self.req_hashes:
                self.req_hashes[rid] = hs
                d = self.demand
                for h in hs:
                    d[h] = d.get(h, 0) + 1
        elif kind == 'request_finished':
            self._release_demand(event.get('request_id'))
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
            if not event.get('is_prefill', True):
                self._release_demand(event.get('request_id'))
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            if step:
                self._access(event.get('block_ids') or [], step.get('now', step.get('time', self.now)), step)
            self.steps.pop(sid, None)
        elif kind == 'lookup':
            if not event.get('hit', True):
                h = str(event.get('content_hash'))
                g = self.ghost.pop(h, None)
                if g is not None:
                    cls, last, f = g
                    self.pending_freq[h] = f + 1
                    if len(self.pending_freq) > 100000:
                        self.pending_freq.pop(next(iter(self.pending_freq)))
                    gap = max(0.0, self.now - last)
                    self._st(cls).add_gap(gap)
                    self.glob.add_gap(gap)
        elif kind == 'block_evicted':
            b = self.blocks.get(block_id)
            self._remove_eligible(block_id)
            if b is not None:
                if b['trial'] is not None and b['content_hash'] is not None:
                    self.ghost[b['content_hash']] = (b['trial'], b['last'], b['freq'])
                    if len(self.ghost) > self.ghost_cap:
                        self.ghost.popitem(last=False)
                b['trial'] = None

    # ---------- decision ----------
    def evict(self, context):
        now = context.get('now', self.now)
        self.now = now
        H = self.horizon * self.HMULT
        g = self.glob
        if g.dirty > 100 or g.n < 1000:
            g.refresh()
        best = None
        oldest = 0.0
        for cls, h in self.heaps.items():
            while h:
                last, nd, bid, gen = h[0]
                e = self.eligible.get(bid)
                if e is None or e[1] != last or e[2] != gen or e[0] != cls or bid in self.protected:
                    heapq.heappop(h)
                    continue
                ch = self.blocks[bid]['content_hash']
                if (ch in self.demand and ch not in self.prot_by_hash
                        and len(self.protected) < self.prot_cap):
                    heapq.heappop(h)
                    self.protected[bid] = ch
                    self.prot_by_hash[ch] = bid
                    continue
                break
            if not h:
                continue
            last, nd, bid, gen = h[0]
            age = max(0.0, now - last)
            oldest = max(oldest, age)
            s = self._st(cls)
            if s.dirty > 100 or s.n < 1000:
                s.refresh()
            gh, gs, gr = g.rate(age, H)
            ph = gh / (gs + 1.0)
            pr = gr / gs if gs > 0 else H
            ch, cs, cr = s.rate(age, H)
            k = self.PRIOR
            if self.VALUE == 'rate':
                v = (ch + k * ph) / (cr + k * max(pr, 1e-3))
            else:
                v = (ch + k * ph) / (cs + k)
            key = (v, -age, nd)
            if best is None or key < best[0]:
                best = (key, cls, bid, gen, age)
        if best is None:
            bid, (cls, last, gen) = next(iter(self.eligible.items()))
            age = now - last
        else:
            _, cls, bid, gen, age = best
            heapq.heappop(self.heaps[cls])
        self._remove_eligible(bid)
        self.horizon = 0.995 * self.horizon + 0.005 * max(1.0, oldest)
        return {'block_id': bid, 'generation': gen}
