"""Priority LRU: a block's key is the time it turned idle plus a bonus that
depends on how likely it is to be reused.

- generated-token blocks are never reused: evicted first
- blocks that were already reused (shared prefixes, earlier turns) get a bonus
- blocks of sessions seen only once get a penalty (most sessions are single)
Within a request, the tail still turns idle before the head, so ties keep
vLLM's tail-first order.
"""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS = 60_000.0      # ms
SINGLE_PENALTY = 300_000.0  # ms
MULTI_BONUS = 30_000.0
SHORT_LEN = 8              # blocks
MID_LEN = 32
MID_PENALTY = 60_000.0
GHOST_BONUS = 0.0
GHOST_SIZE = 100_000


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.sess_reqs = {}   # session -> set of request ids (capped)
        self.sess_last = {}   # session -> last request start time
        self.req_seen = set()
        self.gaps = []
        self.hit_reuse = 0
        self.n_hit_idle = 0
        self.idle_age_on_hit = []
        self.ghost = {}       # hashes of evicted prompt blocks, oldest first
        self.proven = set()   # cached blocks whose hash was evicted before
        self.first_info = {}
        self.req_len = {}     # request -> deepest prompt block cached
        self.evicted = {}
        self.ev_cls = {}
        self.re_cls = {}
        self.re_sn = {}
        self.re_age = []
        self.re_wait = []

    def on_cached(self, block, now):
        if block.hash in self.ghost:
            del self.ghost[block.hash]
            self.proven.add(block.id)
        e = self.evicted.pop(block.hash, None)
        if e is not None:
            t, c, idle_since, oreq, osess, odep = e
            self.re_cls[c] = self.re_cls.get(c, 0) + 1
            if c == "sn":
                L = self.req_len.get(oreq, 0) + 1
                tag = ("same_req" if oreq == block.request else
                       "same_sess" if osess == block.session else "other_sess")
                tag += "|L<32" if L < 32 else "|L<64" if L < 64 else "|L64+"
                tag += "|d<4" if odep < 4 else "|d4+"
                tag += "|none" if osess is None else ""
                self.re_sn[tag] = self.re_sn.get(tag, 0) + 1
            if len(self.re_age) < 20000:
                self.re_age.append(t - (idle_since or t))
                self.re_wait.append(now - t)
        r = block.request
        if not block.is_output:
            if block.depth > self.req_len.get(r, -1):
                self.req_len[r] = block.depth
            fi = self.first_info.get(r)
            if fi is not None and block.depth > fi[2]:
                fi[2] = block.depth
        if r not in self.req_seen:
            self.req_seen.add(r)
            s = block.session
            if s is not None:
                self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
                if self.sess_reqs[s] == 1 and not block.is_output:
                    self.first_info[r] = [s, block.depth, block.depth]
                last = self.sess_last.get(s)
                if last is not None and len(self.gaps) < 5000:
                    self.gaps.append(now - last)
                self.sess_last[s] = now

    def key(self, block, now):
        if block.is_output:
            return -1e18 + now
        k = now
        if block.hits > 0:
            k += HIT_BONUS
        s = block.session
        if s is not None and self.sess_reqs.get(s, 0) >= 2:
            k += MULTI_BONUS
        elif block.id in self.proven:
            # same prefix was computed, evicted and asked for again
            k += GHOST_BONUS
        elif block.hits == 0:
            # first turn: short prompts usually get a follow-up, long ones don't
            L = self.req_len.get(block.request, 0) + 1
            if s is not None and L < SHORT_LEN:
                k += MULTI_BONUS
            elif s is not None and L < MID_LEN:
                k -= MID_PENALTY
            else:
                k -= SINGLE_PENALTY
        return k

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.n_hit_idle += 1
            if block.idle_since is not None and len(self.idle_age_on_hit) < 20000:
                self.idle_age_on_hit.append(now - block.idle_since)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.proven.discard(block.id)
        if not block.is_output:
            ghost = self.ghost
            ghost[block.hash] = None
            if len(ghost) > GHOST_SIZE:
                del ghost[next(iter(ghost))]
        if not block.is_output:
            c = self.cls(block)
            self.ev_cls[c] = self.ev_cls.get(c, 0) + 1
            self.evicted[block.hash] = (now, c, block.idle_since, block.request,
                                        block.session, block.depth)

    def cls(self, block):
        s = block.session
        multi = s is not None and self.sess_reqs.get(s, 0) >= 2
        return ("m" if multi else "s") + ("h" if block.hits > 0 else "n")

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    def stats(self):
        def q(xs):
            if not xs:
                return None
            xs = sorted(xs)
            return [round(xs[int(p * (len(xs) - 1))]) for p in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)]
        counts = {}
        for c in self.sess_reqs.values():
            b = min(c, 30)
            counts[b] = counts.get(b, 0) + 1
        cont = {}
        for s, d0, dmax in self.first_info.values():
            a = "hit0" if d0 == 0 else ("hit<8" if d0 < 8 else "hit8+")
            L = dmax + 1
            b = "<8" if L < 8 else "<32" if L < 32 else "<64" if L < 64 else "<128" if L < 128 else "<256" if L < 256 else "256+"
            for k in (a, b):
                e = cont.setdefault(k, [0, 0])
                e[0] += 1
                e[1] += self.sess_reqs.get(s, 0) >= 2
        d0s = [v[1] for v in self.first_info.values()]
        return {
            "first_turn_continue": cont,
            "first_turn_d0_q": q(d0s),
            "turn_gap_q": q(self.gaps),
            "idle_age_on_hit_q": q(self.idle_age_on_hit),
            "hits_on_idle": self.n_hit_idle,
            "sess_req_hist": counts,
            "requests": len(self.req_seen),
            "evicted_by_class": self.ev_cls,
            "recomputed_by_class": self.re_cls,
            "recomputed_sn": self.re_sn,
            "recomp_idle_age_at_evict_q": q(self.re_age),
            "recomp_wait_after_evict_q": q(self.re_wait),
        }
