"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks by a
key fixed when they turn idle: idle time plus a bonus for blocks reused before
(shared prefixes). Prompt blocks of sessions waiting in the queue go last.
Admission: cheapest uncached prompt first, with aging so the tail does not grow."""
import heapq

from kvpolicy.api import Policy as Base

BS = 16


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # idle generated-token blocks, oldest first
        self.heap = []
        self.idle = {}       # idle prompt block id -> stamp of live heap entry
        self.bsess = {}
        self.seq = 0
        self.depths = {}     # session -> {depth: count of cached prompt blocks}
        self.info = {}       # block id -> (session, depth)
        self.waiting_sessions = set()
        self.aging = params.get("aging", 10.0)    # tokens of cost forgiven per ms waited
        self.hit_bonus = params.get("hit_bonus", 0.0)  # ms per past reuse
        self.max_hits = params.get("max_hits", 4)
        self.n_order = 0
        self.n_reorder = 0
        self.hits_hist = {}
        self.lam = params.get("lam", 0.0)
        self.last = {}       # session -> last time its blocks went idle
        self.gap = {}        # session -> EMA of gap between turns (ms)
        self.seen = set()    # request ids already shown in order()
        self.gsum = 0.0
        self.gn = 0
        self.gh = {}
        self.out_blocks = {}  # session -> output blocks generated so far
        self.nreq = {}        # session -> requests seen so far
        self.gout = 0
        self.turn_bonus = params.get("turn_bonus", 3000.0)  # ms of eviction delay per turn seen
        self.max_turns = params.get("max_turns", 15)
        self.n_late = 0
        self.reach = {}       # k -> sessions that reached turn k
        self.p_bonus = params.get("p_bonus", 20000.0)  # ms of eviction delay at P(return)=1
        self.greq = 0
        self.prefill_ms = params.get("prefill_ms", 1.0)  # cost of one uncached prompt token
        self.decode_ms = params.get("decode_ms", 0.0)    # cost of one generated token

    # ---- cache ----
    def on_cached(self, block, now):
        if block.request not in self.seen:
            self.seen.add(block.request)
            k = self.nreq.get(block.session, 0) + 1
            self.nreq[block.session] = k
            self.reach[k] = self.reach.get(k, 0) + 1
            self.greq += 1
            self.n_late += 1
        if block.is_output:
            s = block.session
            self.out_blocks[s] = self.out_blocks.get(s, 0) + 1
            self.gout += 1
            return
        d = self.depths.setdefault(block.session, {})
        d[block.depth] = d.get(block.depth, 0) + 1
        self.info[block.id] = (block.session, block.depth)

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = block.stamp
        self.bsess[block.id] = block.session
        self.last[block.session] = now
        g0 = self.gsum / self.gn if self.gn else 10000.0
        key = now + self.hit_bonus * min(block.hits, self.max_hits) - self.lam * self.gap.get(block.session, g0) \
            + self.turn_bonus * min(self.nreq.get(block.session, 0), self.max_turns) \
            + self.p_bonus * self.p_return(self.nreq.get(block.session, 0))
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        h = min(block.hits, 10)
        self.hits_hist[h] = self.hits_hist.get(h, 0) + 1
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.bsess.pop(block.id, None)
        inf = self.info.pop(block.id, None)
        if inf is not None:
            d = self.depths.get(inf[0])
            if d is not None:
                c = d.get(inf[1], 0) - 1
                if c > 0:
                    d[inf[1]] = c
                else:
                    d.pop(inf[1], None)
                    if not d:
                        del self.depths[inf[0]]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, idle, protect, bsess = self.heap, self.idle, self.waiting_sessions, self.bsess
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) != stamp:
                continue
            if bsess.get(bid) in protect:
                held.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        for e in held:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        return victims

    def p_return(self, k):
        """Share of sessions that reached turn k and went on to turn k+1."""
        r = self.reach
        return (r.get(k + 1, 0) + 1.0) / (r.get(k, 0) + 1.25)

    def cached_prefix(self, session):
        d = self.depths.get(session)
        if not d:
            return 0
        k = 0
        while k in d:
            k += 1
        return k * BS

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        self.waiting_sessions = {w.session for w in waiting}
        seen = self.seen
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                s = w.session
                k = self.nreq.get(s, 0) + 1
                self.nreq[s] = k
                self.reach[k] = self.reach.get(k, 0) + 1
                self.greq += 1
                if s in self.last:
                    g = w.first_seen - self.last[s]
                    if g > 0:
                        self.gsum += g
                        self.gn += 1
                        b = 0
                        while b < 12 and g > 250 * (2 ** b):
                            b += 1
                        self.gh[b] = self.gh.get(b, 0) + 1
                        old = self.gap.get(s)
                        self.gap[s] = g if old is None else 0.5 * old + 0.5 * g
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        a = self.aging
        pm, dm = self.prefill_ms, self.decode_ms
        gavg = BS * self.gout / max(self.greq - len(waiting), 1)
        keyed = []
        for i, w in enumerate(waiting):
            s = w.session
            done = self.nreq.get(s, 1) - 1
            out = BS * self.out_blocks.get(s, 0) / done if done > 0 else gavg
            cost = pm * max(w.prompt_tokens - self.cached_prefix(s), 0) + dm * out
            keyed.append((cost - a * (now - w.first_seen), i))
        keyed.sort()
        res = [i for _, i in keyed]
        if res != list(range(len(waiting))):
            self.n_reorder += 1
        return res

    def stats(self):
        return {"orders": self.n_order, "reordered": self.n_reorder,
                "gap_hist": dict(sorted(self.gh.items())), "mean_gap": self.gsum / max(self.gn, 1),
                "requests_seen": self.greq,
                "p_return": [round(self.p_return(k), 3) for k in range(1, 41)], "first_seen_in_cache": self.n_late}
