"""Joint policy: queue-aware LRU eviction + cache-aware shortest-work-first
admission with aging.

Eviction: generated-token blocks first (never reused), then LRU prompt blocks,
skipping blocks of sessions that have a request waiting in the queue (they are
about to be hit). If those must go too, the sessions furthest back in the
admission order lose theirs first.

Admission: estimate each waiting request's uncached prompt work from how many
prompt blocks its session holds in cache; admit the cheapest first, but any
request that has waited longer than AGE_MS goes first in arrival order.
"""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 15000.0
PROTECT = True
FIT_FIRST = True   # try requests that look like they fit in free blocks first
FIT_MARGIN = 0   # blocks per running request kept back for decode
HOLD_TOK = 10 ** 9   # hold back requests with more uncached tokens than this...
HOLD_MS = 5000.0   # ...until they have waited this long
CACHED_W = -1.0  # weight of cached prompt tokens in the work estimate
AGE_EDGES = (100.0, 1000.0, 3000.0, 10000.0)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}         # prompt block id -> session, oldest idle first
        self.out_idle = {}     # generated-token blocks
        self.sess_of = {}      # block id -> session
        self.sess_blocks = {}  # session -> cached prompt blocks
        self.waiting_sess = set()
        self.sess_rank = {}
        # measurement
        self.n_fallback = 0
        self.n_held = 0
        self.live = 0          # cached blocks not yet evicted
        self.n_fit_moves = 0
        self.tag = {}          # victim id -> tier
        self.evicted = {}      # hash -> (tier, age bucket)
        self.ev_count = {}
        self.regret = {}

    # ---- cache ----
    def on_cached(self, block, now):
        self.live += 1
        if block.is_output:
            return
        e = self.evicted.pop(block.hash, None)
        if e is not None:
            self.regret[e] = self.regret.get(e, 0) + 1
        if block.session is None:
            return
        self.sess_of[block.id] = block.session
        self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        else:
            self.idle[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.live -= 1
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        t = self.tag.pop(block.id, None)
        if not block.is_output and t is not None:
            age = now - block.idle_since if block.idle_since is not None else 0.0
            b = 0
            while b < len(AGE_EDGES) and age > AGE_EDGES[b]:
                b += 1
            k = (t, b)
            self.evicted[block.hash] = k
            self.ev_count[k] = self.ev_count.get(k, 0) + 1
        s = self.sess_of.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        tag = self.tag
        victims = list(islice(self.out_idle, n))
        if len(victims) >= n:
            return victims
        prot = self.waiting_sess if PROTECT else ()
        skipped = []
        for bid, s in self.idle.items():
            if s is not None and s in prot:
                skipped.append(bid)
                continue
            victims.append(bid)
            tag[bid] = "lru"
            if len(victims) >= n:
                return victims
        self.n_fallback += 1
        if skipped:
            rank, idle = self.sess_rank, self.idle
            skipped.sort(key=lambda b: -rank.get(idle[b], 0))
            for bid in skipped[: n - len(victims)]:
                victims.append(bid)
                tag[bid] = "prot"
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        sb = self.sess_blocks
        bs = self.block_size
        ws = set()
        urgent = []
        rest = []
        for i, w in enumerate(waiting):
            s = w.session
            if s is not None:
                ws.add(s)
            if w.preempted or now - w.first_seen > AGE_MS:
                urgent.append((w.first_seen, i))
                continue
            cached = sb.get(s, 0) * bs if s is not None else 0
            cached = min(cached, w.prompt_tokens)
            if w.prompt_tokens - cached > HOLD_TOK and now - w.first_seen < HOLD_MS:
                self.n_held += 1
                continue
            work = w.prompt_tokens - (1.0 - CACHED_W) * cached
            need = (w.prompt_tokens - cached) // bs + 1
            rest.append((work, w.first_seen, i, need))
        self.waiting_sess = ws
        urgent.sort()
        rest.sort()
        out = [i for _, i in urgent]
        if FIT_FIRST and not urgent:
            free = (self.capacity_blocks - self.live + len(self.idle)
                    + len(self.out_idle) - FIT_MARGIN * running)
            later = []
            for _, _, i, need in rest:
                if need <= free:
                    free -= need
                    out.append(i)
                else:
                    later.append(i)
            if later and len(out) > 0:
                self.n_fit_moves += 1
            out.extend(later)
        else:
            out.extend(i for _, _, i, _ in rest)
        rank = {}
        for r, i in enumerate(out):
            s = waiting[i].session
            if s is not None and s not in rank:
                rank[s] = r
        self.sess_rank = rank
        return out

    def stats(self):
        return {
            "fallbacks": self.n_fallback,
            "held": self.n_held,
            "fit_moves": self.n_fit_moves,
            "live_end": self.live,
            "evicted": {"%s%d" % k: v for k, v in sorted(self.ev_count.items())},
            "regret": {"%s%d" % k: v for k, v in sorted(self.regret.items())},
        }
