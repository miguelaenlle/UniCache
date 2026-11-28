# SPDX-License-Identifier: Apache-2.0
# Complete editable standalone v2 policy; no simulator imports.
# Learned hit-density eviction. Released blocks are grouped by (workload class,
# decode/prompt, previously hit, depth bucket). For every group we learn online the
# distribution of reuse gaps (real hits on cached blocks plus ghost hits on evicted
# hashes) and evict from the (group, idle age) with the lowest expected hits per
# unit of cache time. Within a choice, the deepest block (prefix leaf) goes first.
import heapq
from collections import OrderedDict, defaultdict

BASELINE = 'LRU'

AGE_EDGES = [0.25 * 2 ** i for i in range(16)]  # 0.25 s .. ~8192 s
NB = len(AGE_EDGES) + 1
AGE_MID = [AGE_EDGES[0] / 2] + [(AGE_EDGES[i] + AGE_EDGES[i + 1]) / 2 for i in range(len(AGE_EDGES) - 1)] + [AGE_EDGES[-1] * 1.5]
DEPTH_EDGES = (128, 512, 2048)
PROTECTED = ('__waiting_request_prefix__',)
BIN_WIDTH = 1.0               # seconds of last-access time per eviction bin
PRIOR_LIVES = 30.0            # pseudo-lives borrowed from the global distribution
DECAY_EVERY = 50000           # lives between halving of all statistics
RECOMPUTE_EVERY = 128         # evictions between target re-selection
GHOST_FACTOR = 4              # ghost entries kept per cache block

MODE = 'offset'               # 'offset' (class-aware LRU) or 'density' (learned hit density)
CLASS_AWARE = True            # offsets by class/kind; False = plain LRU (+ waiting-request protection)
MULTI_TURN_PREFIXES = ('ShareGPT-multi-turn', 'text_ShareGPT-multi-turn', 'image_ShareGPT-multi-turn',
                       'search_ShareGPT-multi-turn', 'file_ShareGPT-multi-turn', 'alfred_')
DECODE_ONESHOT_OFFSET = 1e6   # outputs of single-turn requests: never part of a later prompt
PROMPT_ONESHOT_OFFSET = 0.0   # never-hit single-turn prompt blocks, in units of eviction age
DECODE_REUSE_THRESHOLD = 0.2  # a class whose outputs get reused is treated as multi-turn
MULTI_TURN_BONUS = -0.25       # retention of hit conversation blocks at SHARED_HIT_LEVELS, in eviction ages
SHARED_BONUS = 2.0            # (at SHARED_HIT_LEVELS, i.e. 2^levels - 1 hits)
SHARED_HIT_LEVELS = 4         # bonus grows with log2(1 + hits) up to this level          # extra retention of hit (shared) single-turn blocks, in eviction ages
DECODE_MIN_LIVES = 2000       # output blocks seen before a class's decode reuse rate is trusted
TAIL_JUNK_RATE = 0.02         # reuse rate below which a prompt-tail position counts as junk (0 disables)
TAIL_MIN_LIVES = 30         # lives per tail position before its rate is trusted
STALE_QUANTILE = 0.0          # reuse-gap quantile defining a kind's stale age (0 disables)
STALE_MARGIN = 2.0            # stale once idle beyond margin x that quantile's bucket edge
STALE_MIN_REUSES = 200        # reuses needed before a kind's quantile is trusted
STALE_MIN_LIVES = 2000        # lives needed to declare a kind never reused
STALE_DEAD_RATE = 0.01        # reuse rate below which a kind counts as never reused


def _age_bucket(a):
    i = 0
    while i < NB - 1 and a >= AGE_EDGES[i]:
        i += 1
    return i


TAIL_EDGES = (1, 2, 3, 4, 8, 16, 32)   # prompt blocks from the end of the prompt
TAIL_BUCKETS = len(TAIL_EDGES) + 1


def _tail_bucket(d):
    for i, e in enumerate(TAIL_EDGES):
        if d < e:
            return i
    return len(TAIL_EDGES)


def _depth_bucket(d):
    for i, e in enumerate(DEPTH_EDGES):
        if d < e:
            return i
    return len(DEPTH_EDGES)


class _Stats:
    __slots__ = ('lives', 'reuse')

    def __init__(self):
        self.lives = 0.0
        self.reuse = [0.0] * NB

    def scale(self, f):
        self.lives *= f
        self.reuse = [r * f for r in self.reuse]


class Policy:
    CACHE_MODE = 'prefix'

    def __init__(self, config):
        self.config = config
        self.block_size = config.get('block_size', 8)
        self.capacity = config.get('capacity', config.get('gpu_blocks', 50000)) or 50000
        self.now = 0.0
        self.blocks = {}
        self.steps = {}
        self.stats = defaultdict(_Stats)
        self.glob = _Stats()
        self.lives_since_decay = 0.0
        self.ghosts = OrderedDict()
        self.evict_age = 0.0
        self.demand = defaultdict(int)    # content hash -> waiting requests needing it
        self.req_hashes = {}              # waiting request_id -> prefix hashes
        self.n_stale_bins = 0             # diagnostics for local tests
        self._reset_cache()

    def _reset_cache(self):
        self.blocks.clear()
        self.steps.clear()
        self.elig = {}                    # block_id -> (group, bin)
        self.bins = defaultdict(dict)     # group -> {bin: [heap, count]}
        self.bin_keys = defaultdict(list) # group -> lazy min-heap of bin keys
        self.hash_block = {}              # content hash -> resident block_id
        self.target = None
        self.since_recompute = 0

    def _insert(self, block_id, g):
        self._remove_elig(block_id)
        b = self.blocks[block_id]
        k = int(b['last'] // BIN_WIDTH)
        gb = self.bins[g]
        ent = gb.get(k)
        if ent is None:
            ent = gb[k] = [[], 0]
            heapq.heappush(self.bin_keys[g], k)
        heapq.heappush(ent[0], (-b['depth'], block_id))
        ent[1] += 1
        self.elig[block_id] = (g, k)

    def _oldest_bin(self, g, gb):
        h = self.bin_keys[g]
        while h and h[0] not in gb:
            heapq.heappop(h)
        return h[0] if h else min(gb)

    def _protect(self, h, on):
        # Blocks holding a prefix of a waiting (admitted, not yet scheduled) request.
        block_id = self.hash_block.get(h)
        e = self.elig.get(block_id) if block_id is not None else None
        if e is None:
            return
        b = self.blocks[block_id]
        if on and e[0] != PROTECTED:
            self._insert(block_id, PROTECTED)
        elif not on and e[0] == PROTECTED and b['group'] is not None:
            self._insert(block_id, b['group'])

    def _admit(self, request_id, hashes):
        if request_id in self.req_hashes:
            return
        hs = [str(h) for h in hashes if h is not None]
        self.req_hashes[request_id] = hs
        for h in hs:
            self.demand[h] += 1
            if self.demand[h] == 1:
                self._protect(h, True)

    def _scheduled(self, request_id):
        hs = self.req_hashes.pop(request_id, None)
        if not hs:
            return
        for h in hs:
            c = self.demand.get(h, 0) - 1
            if c <= 0:
                self.demand.pop(h, None)
                self._protect(h, False)
            else:
                self.demand[h] = c

    # ---- bookkeeping -------------------------------------------------------
    def _block(self, block_id):
        b = self.blocks.get(block_id)
        if b is None:
            b = self.blocks[block_id] = {'generation': 0, 'depth': 0, 'last': self.now, 'hits': 0,
                                         'wclass': '', 'decode': False, 'released': False,
                                         'hash': None, 'group': None, 'chain': 0, 'tail': TAIL_BUCKETS - 1}
        return b

    def _new_content(self, b):
        b.update(last=self.now, hits=0, wclass='', decode=False, released=False, hash=None, group=None,
                 chain=0, tail=TAIL_BUCKETS - 1)

    def _remove_elig(self, block_id):
        e = self.elig.pop(block_id, None)
        if e is None:
            return
        g, k = e
        gb = self.bins.get(g)
        if gb is not None and k in gb:
            ent = gb[k]
            ent[1] -= 1
            if ent[1] <= 0:
                del gb[k]

    def _record_reuse(self, group, gap):
        if group is None:
            return
        i = _age_bucket(max(0.0, gap))
        self.stats[group].reuse[i] += 1.0
        self.stats[group[:3] + (-1,)].reuse[i] += 1.0
        self.glob.reuse[i] += 1.0

    def _start_life(self, group):
        self.stats[group].lives += 1.0
        self.stats[group[:3] + (-1,)].lives += 1.0
        self.glob.lives += 1.0
        self.lives_since_decay += 1.0
        if self.lives_since_decay >= DECAY_EVERY:
            self.lives_since_decay = 0.0
            for s in self.stats.values():
                s.scale(0.5)
            self.glob.scale(0.5)

    def _access(self, ids, now, step):
        wclass = step.get('workload_class', '') or ''
        out = step.get('output_tokens_len', 0) or 0
        decode_n = (out - 1) // self.block_size + 1 if out else 0
        n = len(ids)
        n_prompt = n - decode_n
        chain = n * self.block_size
        for i, block_id in enumerate(ids):
            b = self._block(block_id)
            if now > b['last']:
                b['last'] = now
            if chain > b['chain']:
                b['chain'] = chain
            b['wclass'] = wclass
            is_decode = decode_n > 0 and i >= n_prompt
            if is_decode and not b['released'] and b['hits'] == 0:
                b['decode'] = True
            elif not is_decode:
                b['decode'] = False
                if not b['released'] and b['hits'] == 0:
                    b['tail'] = _tail_bucket(n_prompt - 1 - i)

    def _eligible(self, block_id, event):
        b = self._block(block_id)
        b['depth'] = event.get('depth', b['depth']) or 0
        b['generation'] = event.get('generation', b['generation'])
        if event.get('content_hash') is not None:
            b['hash'] = str(event['content_hash'])
        b['released'] = True
        new_prompt = not b['decode'] and b['hits'] == 0
        if new_prompt:
            sub = b['tail']
        elif b['hits'] > 0:
            sub = min(SHARED_HIT_LEVELS, (b['hits'] + 1).bit_length() - 1)
        else:
            sub = 0
        g = (b['wclass'], b['decode'], b['hits'] > 0, sub)
        b['group'] = g
        self._start_life(g)
        if b['hash'] is not None:
            self.hash_block[b['hash']] = block_id
        self._insert(block_id, PROTECTED if b['hash'] in self.demand else g)

    def _set_hash(self, b, block_id, h):
        old = b['hash']
        if old is not None and self.hash_block.get(old) == block_id:
            del self.hash_block[old]
        b['hash'] = h
        if h is not None:
            self.hash_block[h] = block_id

    def on_event(self, event):
        self.now = event.get('time', event.get('now', self.now))
        kind = event['kind']
        block_id = event.get('block_id')
        if kind == 'cache_reset':
            self._reset_cache()
        elif kind in ('block_allocated', 'block_created'):
            b = self._block(block_id)
            gen = event.get('generation')
            if kind == 'block_allocated' or gen != b['generation']:
                self._set_hash(b, block_id, None)
                self._new_content(b)
            b['generation'] = gen if gen is not None else b['generation'] + 1
            self._remove_elig(block_id)
        elif kind == 'hash_binding':
            b = self._block(block_id)
            b['depth'] = event.get('depth', b['depth']) or 0
            if event.get('content_hash') is not None:
                self._set_hash(b, block_id, str(event['content_hash']))
        elif kind == 'request_admitted':
            self._admit(event.get('request_id'), event.get('prefix_hashes') or [])
        elif kind == 'request_finished':
            self._scheduled(event.get('request_id'))
        elif kind == 'block_activated':
            b = self._block(block_id)
            if block_id in self.elig:
                self._record_reuse(b['group'], self.now - b['last'])
                self._remove_elig(block_id)
            b['hits'] += 1
        elif kind == 'refcount_changed':
            rc = event.get('refcount', event.get('ref_count', 0)) or 0
            if rc >= 2:
                self._block(block_id)['hits'] += 1
        elif kind == 'eligibility_changed':
            if event.get('eligible', True):
                self._eligible(block_id, event)
            else:
                self._remove_elig(block_id)
        elif kind == 'sequence_step':
            self.steps[event.get('sequence_id')] = event
            if event.get('request_id') in self.req_hashes:
                self._scheduled(event.get('request_id'))
        elif kind == 'sequence_release':
            sid = event.get('sequence_id')
            step = event.get('last_step') or self.steps.get(sid)
            if step:
                self._access(event.get('block_ids') or [], step.get('now', step.get('time', self.now)), step)
            self.steps.pop(sid, None)
        elif kind in ('lookup', 'lookup_completed'):
            if not event.get('hit', True):
                h = event.get('content_hash')
                if h is not None:
                    gh = self.ghosts.pop(str(h), None)
                    if gh is not None:
                        self._record_reuse(gh[0], self.now - gh[1])

    # ---- decision ----------------------------------------------------------
    def _density_table(self, s):
        lives = s.lives + PRIOR_LIVES
        g = self.glob
        gl = max(g.lives, 1.0)
        w = PRIOR_LIVES / gl
        reuse = [s.reuse[j] + w * g.reuse[j] for j in range(NB)]
        horizon = max(self.evict_age, 1.0)
        table = [0.0] * NB
        tail = 0.0
        tail_t = 0.0
        head = sum(reuse)
        for i in range(NB - 1, -1, -1):
            tail += reuse[i]
            tail_t += reuse[i] * AGE_MID[i]
            head -= reuse[i]
            alive = max(lives - head, tail, 1e-9)
            p = min(1.0, tail / alive)
            if tail > 0:
                a = AGE_EDGES[i - 1] if i > 0 else 0.0
                rem = max(tail_t / tail - a, 0.25)
            else:
                rem = 0.0
            cost = p * rem + (1.0 - p) * horizon
            table[i] = p / cost if cost > 0 else 0.0
        return table

    def _tables(self):
        # Raw tables, then make them prefix-consistent: within a class at equal age a
        # parent kind never scores below a child kind (hit >= new prompt >= decode),
        # and density never increases with idle age (parents are never older).
        raw = {g: self._density_table(s) for g, s in self.stats.items()}
        out = {}
        for g in self.bins:
            if g == PROTECTED:
                out[g] = [float('inf')] * NB
                continue
            wc, dec, hit, db = g
            kinds = [(wc, True, False, db)]
            if not dec or hit:
                kinds.append((wc, False, False, db))
            if hit:
                kinds.append((wc, False, True, db))
            t = [0.0] * NB
            for k in kinds:
                r = raw.get(k)
                if r is not None:
                    t = [max(x, y) for x, y in zip(t, r)]
            for i in range(NB - 2, -1, -1):
                if t[i + 1] > t[i]:
                    t[i] = t[i + 1]
            out[g] = t
        return out

    def _decode_reused(self, wc):
        # Learned from real and ghost hits on this class's output blocks. Until enough
        # evidence exists, fall back to the class name.
        s = self.stats.get((wc, True, False, -1))
        if s is None or s.lives < DECODE_MIN_LIVES:
            return wc.startswith(MULTI_TURN_PREFIXES)
        return sum(s.reuse) > DECODE_REUSE_THRESHOLD * s.lives

    def _multi_turn(self, wc):
        if wc.startswith(MULTI_TURN_PREFIXES):
            return True
        s = self.stats.get((wc, True, False, -1))
        return s is not None and s.lives >= 50 and sum(s.reuse) > DECODE_REUSE_THRESHOLD * s.lives

    def _offset(self, g):
        # Class-aware LRU: seconds subtracted from a group's last-access time.
        if g == PROTECTED:
            return -1e12
        if not CLASS_AWARE:
            return 0.0
        wc, dec, hit, tb = g
        if dec and not hit and not self._decode_reused(wc):
            return DECODE_ONESHOT_OFFSET
        if self._multi_turn(wc):
            return -MULTI_TURN_BONUS * self.evict_age
        if hit:
            return -SHARED_BONUS * self.evict_age * max(tb, 1) / SHARED_HIT_LEVELS
        if dec:
            return 0.0
        if self._tail_junk(wc, tb):
            return DECODE_ONESHOT_OFFSET
        return PROMPT_ONESHOT_OFFSET * self.evict_age

    def _tail_junk(self, wc, tb):
        # Never-hit single-turn prompt blocks this close to the prompt end (and every
        # position closer to it) are almost never reused: the request-unique suffix.
        if not TAIL_JUNK_RATE:
            return False
        for j in range(tb + 1):
            s = self.stats.get((wc, False, False, j))
            if s is None or s.lives < TAIL_MIN_LIVES or sum(s.reuse) >= TAIL_JUNK_RATE * s.lives:
                return False
        return True

    def _stale_ages(self):
        # Per (class, decode, hit) kind: idle age beyond which almost no reuse was ever
        # observed (real + ghost hits). A kind whose parents may be stale-protected is
        # bounded by its parent kinds so prefixes are never evicted before suffixes.
        raw = {}
        for key, s in self.stats.items():
            if key[3] != -1:
                continue
            tot = sum(s.reuse)
            if tot < STALE_MIN_REUSES:
                if s.lives >= STALE_MIN_LIVES and tot < STALE_DEAD_RATE * s.lives:
                    raw[key[:3]] = 0.0    # essentially never reused
                continue
            acc = 0.0
            for i in range(NB):
                acc += s.reuse[i]
                if acc >= STALE_QUANTILE * tot:
                    break
            if i >= NB - 1:
                continue
            raw[key[:3]] = AGE_EDGES[i] * STALE_MARGIN
        seen = {k[:3] for k in self.stats if k[3] == -1}
        out = {}
        for k3 in seen:
            wc, dec, hit = k3
            # a kind and the kinds that can sit below it in a chain
            kinds = [k3, (wc, True, False)]
            if hit:
                kinds.append((wc, False, False))
            a = 0.0
            for c in kinds:
                if c not in seen:
                    continue
                ca = raw.get(c)
                if ca is None:
                    a = None
                    break
                a = max(a, ca)
            if a is not None:
                out[k3] = a
        return out

    def _select(self):
        best = None
        now = self.now
        if MODE == 'offset':
            stale_age = self._stale_ages() if STALE_QUANTILE else {}
            for g, gb in self.bins.items():
                if not gb:
                    continue
                off = self._offset(g)
                k = self._oldest_bin(g, gb)
                sa = stale_age.get(g[:3]) if g != PROTECTED else None
                stale = 0 if sa is not None and now - (k + 1) * BIN_WIDTH > sa else 1
                key = (stale, k * BIN_WIDTH - off, k)
                if not stale:
                    self.n_stale_bins += 1
                if best is None or key < best[0]:
                    best = (key, g, k)
            self.target = None if best is None else (best[1], best[2])
            self.since_recompute = 0
            return
        tables = self._tables()
        for g, gb in self.bins.items():
            if not gb:
                continue
            table = tables[g]
            for k in gb:
                age = now - (k + 0.5) * BIN_WIDTH
                d = table[_age_bucket(age)]
                key = (d, k)
                if best is None or key < best[0]:
                    best = (key, g, k)
        self.target = None if best is None else (best[1], best[2])
        self.since_recompute = 0

    def evict(self, context):
        self.now = context.get('now', self.now)
        for _ in range(3):
            if self.target is None or self.since_recompute >= RECOMPUTE_EVERY:
                self._select()
            if self.target is None:
                break
            g, k = self.target
            ent = self.bins.get(g, {}).get(k)
            while ent is not None and ent[0]:
                _, block_id = heapq.heappop(ent[0])
                if self.elig.get(block_id) == (g, k):
                    self._remove_elig(block_id)
                    self.since_recompute += 1
                    b = self.blocks[block_id]
                    age = max(0.0, self.now - b['last'])
                    if MODE != 'offset':
                        self.evict_age = age if self.evict_age == 0.0 else 0.999 * self.evict_age + 0.001 * age
                    else:
                        off = self._offset(g)
                        if -1e9 < off < 1e5:
                            # plain-LRU-equivalent age of the victim
                            age = max(0.0, age + off)
                            self.evict_age = age if self.evict_age == 0.0 else 0.99 * self.evict_age + 0.01 * age
                    if b['hash'] is not None:
                        self.ghosts[b['hash']] = (b['group'], b['last'])
                        self.ghosts.move_to_end(b['hash'])
                        while len(self.ghosts) > GHOST_FACTOR * self.capacity:
                            self.ghosts.popitem(last=False)
                    return {'block_id': block_id, 'generation': b['generation']}
            if ent is not None:
                self.bins[g].pop(k, None)
            self.target = None
        # Fallback: any eligible block.
        block_id = next(iter(self.elig))
        self._remove_elig(block_id)
        return {'block_id': block_id, 'generation': self.blocks[block_id]['generation']}
