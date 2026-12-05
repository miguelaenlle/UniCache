"""Joint policy: output blocks evicted first, then prompt blocks by idle time
(hit blocks kept longer); waiting requests admitted shortest estimated
prefill first, with aging so nobody waits too long."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 30000.0   # each past hit keeps a block as if it went idle this much later
AGE_TOKENS_PER_MS = 1e6# aging: each ms waited counts as this many prompt tokens less
MAX_HIT_BONUS = 5
SESS_BONUS_MS = 0.0  # blocks of sessions already past their first turn


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.session_blocks = {}  # session -> deepest cached prompt depth + 1
        self.sess_req = {}  # session -> last request that cached a block
        self.sess_turns = {}  # session -> requests seen caching blocks
        self.req_info = {}  # request -> [prompt blocks, output blocks, session]
        self.st = {"hits": 0, "hit_output": 0, "evict_age_sum_s": 0.0, "evicts": 0,
                   "evict_output": 0, "cached_output": 0, "cached_prompt": 0}

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return (0, now)
        t = self.sess_turns.get(block.session, 1)
        return (1, now + HIT_BONUS_MS * min(block.hits, MAX_HIT_BONUS)
                + (SESS_BONUS_MS if t >= 2 else 0.0))

    def on_cached(self, block, now):
        self.st["cached_output" if block.is_output else "cached_prompt"] += 1
        s = block.session
        r = self.req_info.get(block.request)
        if r is None:
            r = self.req_info[block.request] = [0, 0, s]
        if block.is_output:
            r[1] += 1
        elif block.depth + 1 > r[0]:
            r[0] = block.depth + 1
        if s is not None and self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1
        if s is not None and not block.is_output:
            d = block.depth + 1
            if d > self.session_blocks.get(s, 0):
                self.session_blocks[s] = d

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        st = self.st
        st["hits"] += 1
        if block.is_output:
            st["hit_output"] += 1
        d = block.depth
        b = "d0-7" if d < 8 else "d8-31" if d < 32 else "d32-127" if d < 128 else "d128+"
        st[b] = st.get(b, 0) + 1
        hb = "h0" if block.hits <= 1 else "h1-4" if block.hits <= 5 else "h5+"
        st[hb] = st.get(hb, 0) + 1
        if was_idle and block.idle_since is not None:
            gap = now - block.idle_since
            g = "g<1s" if gap < 1e3 else "g<10s" if gap < 1e4 else "g<60s" if gap < 6e4 else "g<300s" if gap < 3e5 else "g>300s"
            st[g] = st.get(g, 0) + 1

    def stats(self):
        st = dict(self.st)
        bins = {}
        prev = {}
        pairs = []
        for p, o, s in self.req_info.values():
            k = "p<8" if p < 8 else "p<16" if p < 16 else "p<32" if p < 32 else "p<64" if p < 64 else "p64+"
            b = bins.setdefault(k, [0, 0, 0])
            b[0] += 1
            b[1] += o
            b[2] += o * o
            if s is not None:
                if s in prev:
                    pairs.append((prev[s], o))
                prev[s] = o
        for k, (n, a, a2) in bins.items():
            m = a / n
            st["out_" + k] = [n, round(m, 1), round(max(a2 / n - m * m, 0) ** 0.5, 1)]
        if len(pairs) > 2:
            n = len(pairs)
            mx = sum(x for x, _ in pairs) / n
            my = sum(y for _, y in pairs) / n
            cxy = sum((x - mx) * (y - my) for x, y in pairs)
            cx = sum((x - mx) ** 2 for x, _ in pairs)
            cy = sum((y - my) ** 2 for _, y in pairs)
            st["turn_out_corr"] = [n, round(cxy / max((cx * cy) ** 0.5, 1e-9), 3)]
        n = len(self.req_info)
        st["sessions"] = len(self.sess_turns)
        st["requests"] = n
        tb = {}
        for t in self.sess_turns.values():
            tb[t] = tb.get(t, 0) + 1
        st["turn_hist"] = sorted(tb.items())
        return st

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        st = self.st
        st["evicts"] += 1
        if block.is_output:
            st["evict_output"] += 1
        elif block.idle_since is not None:
            st["evict_age_sum_s"] += (now - block.idle_since) / 1e3
        s = block.session
        if s is not None and not block.is_output:
            if self.session_blocks.get(s, 0) > block.depth:
                self.session_blocks[s] = block.depth

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sb = self.session_blocks
        keys = []
        for i, w in enumerate(waiting):
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(w.prompt_tokens - max(cached, w.computed_tokens), 0)
            keys.append((cost - AGE_TOKENS_PER_MS * (now - w.first_seen), i))
        keys.sort()
        return [i for _, i in keys]
