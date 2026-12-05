"""Joint policy: value-aware eviction, shortest-uncached-work-first admission.

Eviction key (smallest evicted first): output blocks, then prompt blocks of
sessions that have sent only one request (most never send another), then by
hits, then oldest idle. Admission sorts by the prompt tokens a request will
likely have to compute, estimated from its session's cached prefix.
"""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp of the live heap entry
        self.seq = 0
        self.sess_reqs = {}   # session -> set of request ids seen
        self.sess_depths = {} # session -> set of cached prompt-block depths
        self.prefix = {}      # session -> cached contiguous blocks (memo)
        self.n_order = 0
        self.block_sess = {}  # idle prompt block id -> session
        self.protected = set()  # sessions with a request waiting
        self.req_out = {}     # request -> output blocks cached
        self.sess_out = {}    # session -> output blocks of its latest request
        self.glob_out = 0
        self.w_out = float(params.get("w_out", 16.0))  # prompt tokens per output block

    # ---- cache ----
    def key(self, block):
        if block.is_output:
            return (0, 0)
        multi = len(self.sess_reqs.get(block.session, ())) >= 2
        return (1 + multi, block.hits)

    def on_cached(self, block, now):
        s = block.session
        if block.is_output:
            r = block.request
            c = self.req_out.get(r, 0) + 1
            self.req_out[r] = c
            if s is not None:
                self.sess_out[s] = c
            self.glob_out += 1
        if s is None:
            return
        reqs = self.sess_reqs.get(s)
        if reqs is None:
            reqs = self.sess_reqs[s] = set()
        reqs.add(block.request)
        if not block.is_output:
            d = self.sess_depths.get(s)
            if d is None:
                d = self.sess_depths[s] = set()
            d.add(block.depth)
            self.prefix.pop(s, None)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if not block.is_output:
            self.block_sess[block.id] = block.session
        heapq.heappush(self.heap, (self.key(block), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.block_sess.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            d = self.sess_depths.get(s)
            if d is not None:
                d.discard(block.depth)
                self.prefix.pop(s, None)

    def select_victims(self, n, now):
        # Blocks of sessions with a request waiting in the queue are skipped
        # while anything else is evictable.
        victims, heap, idle, prot = [], self.heap, self.idle, self.protected
        kept = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) == stamp:
                if prot and self.block_sess.get(bid) in prot:
                    kept.append(e)
                    continue
                del idle[bid]
                victims.append(bid)
        if len(victims) < n:
            kept.sort()
            for e in kept:
                if len(victims) >= n:
                    heapq.heappush(heap, e)
                    continue
                del idle[e[2]]
                victims.append(e[2])
        else:
            for e in kept:
                heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def cached_tokens(self, s):
        if s is None:
            return 0
        p = self.prefix.get(s)
        if p is None:
            d = self.sess_depths.get(s, ())
            p = 0
            while p in d:
                p += 1
            self.prefix[s] = p
        return p * self.block_size

    def order(self, waiting, running, now):
        self.n_order += 1
        cost = []
        self.protected = {w.session for w in waiting if w.session is not None}
        prior = self.glob_out / len(self.req_out) if self.req_out else 0.0
        so, wo = self.sess_out, self.w_out
        for i, w in enumerate(waiting):
            left = w.prompt_tokens - max(w.computed_tokens, self.cached_tokens(w.session))
            out = so.get(w.session, prior) if w.session is not None else prior
            cost.append((max(left, 0) + wo * out, i))
        cost.sort()
        return [i for _, i in cost]

    def stats(self):
        outs = sorted(self.req_out.values())
        q = lambda p: outs[int(p * (len(outs) - 1))] if outs else 0
        return {"sessions": len(self.sess_reqs), "order_calls": self.n_order,
                "reqs_with_output": len(outs),
                "out_blocks_p10_50_90_99": [q(.1), q(.5), q(.9), q(.99)],
                "out_blocks_mean": sum(outs) / len(outs) if outs else 0}
