"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks in
least-recently-idle order, but blocks of sessions that have a request waiting
in the queue are kept until nothing else is left (that request is about to
hit them).

Admission: shortest estimated uncached prompt first, with aging so long
prompts are not starved. The cached part of a waiting prompt is estimated from
the contiguous prefix of its session's prompt blocks still in the cache.
"""
from itertools import islice

from kvpolicy.api import Policy as Base

AGE_MS = 1000.0     # every AGE_MS of waiting halves a request's effective cost
HIT_KEEP = 10 ** 9  # protecting reused blocks hurt badly (submission 4)
MIN_COST = 256.0
SESSIONLESS_FIRST = True
SINGLE_FIRST = False  # True hurt (submission 9)
PROTECT_WAITING = True  # False cost ~80 ms (submission 10)
OUT_W = 0.0         # >0 did not help: last output length predicts poorly        # prompt-token cost of one predicted generated token


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # output blocks, oldest idle first
        self.idle = {}       # prompt blocks, oldest idle first
        self.sess_depths = {}  # session -> set of cached prompt-block depths
        self.block_info = {}   # id -> (session, depth) for cached prompt blocks
        self.waiting_sessions = set()
        self.protected_skips = 0
        self.req_out = {}      # request -> output blocks cached so far
        self.sess_last = {}    # session -> (request, output blocks) of its latest output
        self.out_sum = 0
        self.out_reqs = 0
        self.sess_reqs = {}    # session -> (latest request, requests seen)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.session is None:
            return
        if block.is_output:
            r = block.request
            c = self.req_out.get(r, 0)
            if c == 0:
                self.out_reqs += 1
            self.req_out[r] = c + 1
            self.out_sum += 1
            self.sess_last[block.session] = (r, c + 1)
            return
        last = self.sess_reqs.get(block.session)
        if last is None or last[0] != block.request:
            self.sess_reqs[block.session] = (block.request, (last[1] if last else 0) + 1)
        self.block_info[block.id] = (block.session, block.depth)
        self.sess_depths.setdefault(block.session, set()).add(block.depth)

    def on_idle(self, block, now):
        if block.is_output or (block.session is None and SESSIONLESS_FIRST):
            self.idle_out[block.id] = None
        else:
            self.idle.pop(block.id, None)
            self.idle[block.id] = (block.session, block.hits)

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        info = self.block_info.pop(block.id, None)
        if info is not None:
            s = self.sess_depths.get(info[0])
            if s is not None:
                s.discard(info[1])
                if not s:
                    del self.sess_depths[info[0]]

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        if len(victims) >= n:
            return victims
        ws = self.waiting_sessions
        sr = self.sess_reqs
        old_single, rest, reused, deferred = [], [], [], []
        for bid, (sess, hits) in self.idle.items():
            if PROTECT_WAITING and sess in ws:
                deferred.append(bid)
            elif hits >= HIT_KEEP:
                reused.append(bid)
            elif SINGLE_FIRST and hits == 0 and sr.get(sess, (0, 0))[1] <= 1:
                old_single.append(bid)
                if len(victims) + len(old_single) >= n:
                    break
            else:
                rest.append(bid)
        # Unshared blocks of one-request sessions (most never return) first,
        # then LRU, then reused blocks, then waiting sessions' blocks.
        for group in (old_single, rest, reused, deferred):
            victims.extend(group[:n - len(victims)])
        return victims

    def _cached_tokens(self, session):
        s = self.sess_depths.get(session)
        if not s:
            return 0
        d = 0
        while d in s:
            d += 1
        return d * self.block_size

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        keys = []
        mean_out = self.out_sum / self.out_reqs if self.out_reqs else 0.0
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-1.0, i))
                continue
            cached = self._cached_tokens(w.session) if w.session is not None else 0
            cached = min(cached, w.prompt_tokens)
            last = self.sess_last.get(w.session)
            out_blocks = last[1] if last is not None else mean_out
            cost = max(w.prompt_tokens - cached, MIN_COST) + OUT_W * out_blocks * self.block_size
            age = max(now - w.first_seen, 0.0)
            keys.append((cost / (1.0 + age / AGE_MS), i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        outs = sorted(self.req_out.values())
        q = (lambda p: outs[int(p * (len(outs) - 1))]) if outs else (lambda p: 0)
        return {"protected_skips": self.protected_skips,
                "out_blocks_mean": self.out_sum / max(self.out_reqs, 1),
                "out_blocks_p10_50_90": [q(0.1), q(0.5), q(0.9)],
                "sessions": len(self.sess_last)}
