"""Output blocks first; prompt blocks by idle time plus bonuses for reuse.

A prompt block's eviction key is the time it turned idle plus extra life for
  - how often its prefix hash has been used (cached or hit), across evictions,
  - how many turns its session has had (multi-turn sessions keep going).
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base

USE_BONUS = 120000.0 # ms of extra life per past reuse of the prefix hash
MAX_USES = 3
TURN_BONUS = 60000.0  # ms per turn already seen beyond the first
MAX_TURNS = 1
SHORT_LEN = 16        # first prompts shorter than this many blocks often get a follow-up
SHORT_BONUS = 30000.0
LONG_PENALTY = 0.0  # unhit blocks of a long one-shot first prompt (hurt when > 0)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.uses = {}        # prefix hash -> times cached or hit
        self.turns = {}       # session -> requests seen
        self.last_req = {}    # session -> latest request
        self.cont = {}
        self.first_len = {}
        self.ev_sess = {}
        self.st = defaultdict(int)
        self.ev_time = {}
        self.gap_o = defaultdict(int)
        self.dep_o = defaultdict(int)

    def on_cached(self, block, now):
        if block.is_output:
            return
        h = block.hash
        self.uses[h] = self.uses.get(h, 0) + 1
        s = block.session
        if s is not None and self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.turns[s] = self.turns.get(s, 0) + 1
            if self.turns[s] == 2:
                self.cont[s] = 1
        if s is not None and self.turns[s] == 1:
            self.first_len[s] = max(self.first_len.get(s, 0), block.depth)
        es = self.ev_sess.pop(h, None)
        if es is not None:
            et = self.ev_time.pop(h)
            if es != s:
                self.gap_o[min(int((now - et) // 20000), 15)] += 1
                self.dep_o[min(block.depth // 8, 12)] += 1
            self.st["regret_same" if es == s else "regret_other"] += 1
            if es == s:
                self.st["regret_same_t%d" % min(self.turns[s], 4)] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        key = now + USE_BONUS * min(block.hits, MAX_USES)
        t = self.turns.get(block.session, 1)
        if t >= 2:
            key += TURN_BONUS * min(t - 1, MAX_TURNS)
        elif self.first_len.get(block.session, 99) < SHORT_LEN:
            key += SHORT_BONUS
        elif not block.hits:
            key -= LONG_PENALTY
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if not block.is_output:
            h = block.hash
            self.uses[h] = self.uses.get(h, 0) + 1
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out.pop(block.id, None)
        if not block.is_output:
            self.ev_sess[block.hash] = block.session
            self.ev_time[block.hash] = now

    def stats(self):
        r = dict(self.st)
        tot, con = defaultdict(int), defaultdict(int)
        for s, l in self.first_len.items():
            b = min(l // 16, 12)
            tot[b] += 1
            con[b] += self.cont.get(s, 0)
        r["cont_by_len16"] = {k: "%d/%d" % (con[k], tot[k]) for k in sorted(tot)}
        r["gap_other20s"] = dict(sorted(self.gap_o.items()))
        r["depth_other8"] = dict(sorted(self.dep_o.items()))
        u = defaultdict(int)
        uw = defaultdict(int)
        for h, c in self.uses.items():
            b = c if c < 6 else (10 if c < 20 else (50 if c < 100 else 100))
            u[b] += 1
            uw[b] += c
        r["hash_uses"] = {k: "%d hashes/%d uses" % (u[k], uw[k]) for k in sorted(u)}
        return r

    def select_victims(self, n, now):
        victims = []
        out = self.out
        while out and len(victims) < n:
            bid = next(iter(out))
            del out[bid]
            victims.append(bid)
        heap, idle = self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims
