"""Joint policy: eviction prefers generated-token blocks, then blocks of sessions
that never came back, then least recently idle; admission is shortest estimated
uncached work first, with aging so nothing starves."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.1 # waiting 1 ms is worth this many tokens of work
SESSION_BONUS_MS = 60000.0  # idle blocks of returning sessions look this much younger
MAX_TURN_STEPS = 1  # the session bonus grows with turns seen, up to this many times (3: 7755 ms, hurt)
HIT_BONUS_MS = 0.0 # per past reuse of the block, up to 4 (20 s: 7701 ms, hurt)
DECODE_W = 0.0  # cost of one expected generated token in prompt tokens (1: 7112, 10: 7344 ms)
ORPHANS = False  # evict first the idle blocks behind an evicted block of the same session (hurt)
DEPTH_MS = 1e-3  # each block deeper in its prompt looks this much older (20: 7244 ms, hurt)
CACHED_W = 0.1  # cost of a cached prompt token relative to an uncached one
PIN_WAITING = False  # keep idle blocks of queued sessions (hurt: 7249 vs 6852 ms)
STARVE_MS = 45000.0 # anything waiting longer goes first, oldest first


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.sess_turns = defaultdict(int)   # session -> requests seen
        self.block_sess = {}
        self.seen_req = set()
        self.n_order = 0
        self.sess_idle = defaultdict(dict)   # session -> idle prompt block -> (depth, stamp)
        self.n_orphans = 0
        self.waiting_sess = set()
        self.req_out = {}                    # request -> output blocks so far
        self.sess_out = defaultdict(int)     # session -> output blocks
        self.sess_reqs = defaultdict(int)    # session -> requests with output
        self.tot_out = 0
        self.n_reorder = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return -1e18
        t = block.idle_since if block.idle_since is not None else now
        turns = self.sess_turns.get(block.session, 0) if block.session is not None else 0
        if turns > 1:
            t += SESSION_BONUS_MS * min(turns - 1, MAX_TURN_STEPS)
        if block.hits:
            t += HIT_BONUS_MS * min(block.hits, 4)
        # deeper blocks first within the same instant
        return t - block.depth * DEPTH_MS

    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            if r not in self.req_out:
                self.req_out[r] = 0
                self.sess_reqs[block.session] += 1
            self.req_out[r] += 1
            self.sess_out[block.session] += 1
            self.tot_out += 1
        else:
            self.block_sess[block.id] = block.session
            if block.session is not None:
                self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))
        if ORPHANS and block.session is not None and not block.is_output:
            self.sess_idle[block.session][block.id] = (block.depth, block.stamp)

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if block.session is not None:
            d = self.sess_idle.get(block.session)
            if d:
                d.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.block_sess.pop(block.id, None)
        if s is not None:
            self.sess_blocks[s] -= 1
            d = self.sess_idle.get(s)
            if d:
                d.pop(block.id, None)
                # blocks deeper in this session's prefix can no longer be hit
                if not ORPHANS:
                    return
                cut = block.depth
                for bid, (depth, stamp) in d.items():
                    if depth > cut and self.idle.get(bid) == stamp:
                        self.seq += 1
                        heapq.heappush(self.heap, (-1e17, self.seq, bid, stamp))
                        self.n_orphans += 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        pinned, bsess, kept = self.waiting_sess, self.block_sess, []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if pinned and bsess.get(bid) in pinned:
                    kept.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        for e in kept:
            if len(victims) < n:  # nothing else left: give up the pin
                if idle.get(e[2]) == e[3]:
                    del idle[e[2]]
                    victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        if PIN_WAITING:
            self.waiting_sess = {w.session for w in waiting if w.session is not None}
        for w in waiting:
            if w.request not in self.seen_req:
                self.seen_req.add(w.request)
                if w.session is not None:
                    self.sess_turns[w.session] += 1
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks
        so, sr = self.sess_out, self.sess_reqs
        nreq = len(self.req_out)
        glob = self.tot_out / nreq if nreq else 8.0

        def est_out(s):
            k = sr.get(s, 0)
            return (so[s] + glob) / (k + 1) if k else glob

        def cost(i):
            w = waiting[i]
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            unc = max(w.prompt_tokens - cached, 0)
            work = unc + CACHED_W * (w.prompt_tokens - unc) + 256
            if DECODE_W:
                work += DECODE_W * bs * est_out(w.session)
            if now - w.first_seen > STARVE_MS:
                return -1e12 + w.first_seen
            return work - AGE_TOKENS_PER_MS * (now - w.first_seen)

        out = sorted(range(len(waiting)), key=cost)
        if out != list(range(len(waiting))):
            self.n_reorder += 1
        return out

    def stats(self):
        nreq = len(self.req_out)
        return {"mean_out_tokens": self.tot_out * self.block_size / nreq if nreq else 0,
                "orphans": self.n_orphans,
                "orders": self.n_order, "reordered": self.n_reorder,
                "sessions": len(self.sess_turns),
                "multi_turn_sessions": sum(1 for v in self.sess_turns.values() if v > 1)}
