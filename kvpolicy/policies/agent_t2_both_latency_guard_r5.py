"""Joint policy: output-first eviction, then LRU; admission by estimated
remaining work (uncached prompt + predicted decode), with aging so long waits
are bounded."""
import heapq

from kvpolicy.api import Policy as Base

AGE = 0.1       # tokens of estimated cost forgiven per ms of waiting
DECODE_W = 0.0  # weight of one predicted output token vs one prompt token
PRIOR_OUT = 8    # predicted output blocks for a session not seen generating
RETURN_BONUS = 300000.0 # ms of extra life for sessions that came back / shared blocks
OUT_KEY = -1e18  # generated-token blocks are never reused: evict them first


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}          # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_blocks = {}   # session -> cached prompt blocks
        self.block_sess = {}    # id -> session (prompt blocks only)
        self.sess_req = {}      # session -> its latest generating request
        self.sess_out = {}      # session -> output blocks of that request
        self.sess_last = {}     # session -> latest request that cached a prompt block
        self.sess_turns = {}    # session -> requests that cached prompt blocks
        self.age = params.get("age", AGE)
        self.decode_w = params.get("decode_w", DECODE_W)
        self.n_order = 0
        self.n_reordered = 0

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return OUT_KEY
        if block.hits or self.sess_turns.get(block.session, 0) >= 2:
            return now + RETURN_BONUS
        return now

    def on_cached(self, block, now):
        s = block.session
        if s is None:
            return
        if block.is_output:
            if self.sess_req.get(s) != block.request:
                self.sess_req[s] = block.request
                self.sess_out[s] = 0
            self.sess_out[s] += 1
            return
        if self.sess_last.get(s) != block.request:
            self.sess_last[s] = block.request
            self.sess_turns[s] = self.sess_turns.get(s, 0) + 1
        self.block_sess[block.id] = s
        self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = self.block_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks[s] - 1
            if c:
                self.sess_blocks[s] = c
            else:
                del self.sess_blocks[s]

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
        self.n_order += 1
        if len(waiting) < 2:
            return list(range(len(waiting)))
        sb, so, bs, age = self.sess_blocks, self.sess_out, self.block_size, self.age
        dw = self.decode_w * bs
        scored = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = sb.get(s, 0) * bs if s is not None else 0
            cost = w.prompt_tokens - min(cached, w.prompt_tokens)
            cost += dw * so.get(s, PRIOR_OUT)
            scored.append((cost - age * (now - w.first_seen), i))
        scored.sort()
        out = [i for _, i in scored]
        if out != list(range(len(waiting))):
            self.n_reordered += 1
        return out

    def stats(self):
        return {"order_calls": self.n_order, "reordered": self.n_reordered,
                "sessions_cached": len(self.sess_blocks)}
