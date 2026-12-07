"""Joint policy.

Eviction: generated-token blocks first (never reused). Prompt blocks by least
recently used, with extra life for blocks of sessions already past their first
turn and for blocks that have been reused: those are the ones likely hit again.

Admission: aged shortest-job-first. Each waiting request gets the key
  first_seen + C * (prompt tokens not expected in cache) + D * (predicted output tokens)
and the smallest goes first. The output prediction blends the session's previous
turns (correlation ~0.55 turn to turn) with the mean output of finished requests
of similar prompt length, learned online.
"""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}
        self.seq = 0
        self.c = params.get("c", 4.0)  # ms of queue priority per uncached prompt token
        self.e = params.get("e", 0.0)  # extra credit per cached token: use the hit before it is evicted
        self.d = params.get("d", 0.0)  # ms of queue priority per predicted output token
        self.b_turn = params.get("b_turn", 200000.0)  # ms of extra life, multi-turn session
        self.turn_n = [0] * 17  # sessions that reached k turns
        self.turn_ret = [0] * 17  # of those, sessions that reached k + 1
        self.b_hit = params.get("b_hit", 200000.0)  # ms of extra life, block reused before
        self.sess_cached = defaultdict(int)  # session -> prompt blocks in cache
        self.sess_last = {}  # session -> last request seen computing blocks
        self.sess_turns = defaultdict(int)  # session -> requests seen computing blocks
        self.sess_out = {}  # session -> smoothed output blocks of its finished turns
        self.req_out = defaultdict(int)  # request -> output blocks so far
        self.req_prompt = {}  # request -> prompt tokens (seen in the queue)
        self.finished = set()
        self.bk_sum = [47.0 * 5] * 8  # output blocks by prompt bucket (2k tokens), prior 47
        self.bk_n = [5] * 8
        self.first_bucket = {}
        self.returned = set()
        self.fb_n = [0] * 8
        self.fb_ret = [0] * 8

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.req_out[block.request] += 1
        s = block.session
        if s is not None:
            if self.sess_last.get(s) != block.request:
                self.sess_last[s] = block.request
                self.sess_turns[s] += 1
                k = self.sess_turns[s]
                if k <= 16:
                    self.turn_n[k] += 1
                    self.turn_ret[k - 1] += 1
            if not block.is_output:
                self.sess_cached[s] += 1

    def _finish(self, block):
        # a request's blocks turn idle only when it ends
        r = block.request
        self.finished.add(r)
        out = self.req_out.pop(r, 0)
        p = self.req_prompt.pop(r, None)
        if p is not None:
            b = min(p // 2048, 7)
            self.bk_sum[b] += out
            self.bk_n[b] += 1
        s = block.session
        if s is not None:
            prev = self.sess_out.get(s)
            self.sess_out[s] = out if prev is None else 0.5 * prev + 0.5 * out

    def on_idle(self, block, now):
        if block.request not in self.finished:
            self._finish(block)
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = (0, now)
        else:
            t = now
            s = block.session
            if self.sess_turns.get(s, 0) >= 2:
                t += self.b_turn
            elif s is not None:
                # first turn: extra life in proportion to how often such sessions return
                fb = self.first_bucket.get(s)
                if fb is not None:
                    r = (self.fb_ret[fb] + 3.0) / (self.fb_n[fb] + 10.0)
                    t += self.b_turn * min(1.0, r / 0.56)
            if block.hits:
                t += self.b_hit
            k = (1, t)
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_cached[block.session] -= 1
        self.idle.pop(block.id, None)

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
        rp = self.req_prompt
        for w in waiting:
            if w.request not in rp and w.request not in self.finished:
                rp[w.request] = w.prompt_tokens
                s = w.session
                if s is not None:
                    if s not in self.first_bucket:
                        self.first_bucket[s] = min(w.prompt_tokens // 2048, 7)
                        self.fb_n[self.first_bucket[s]] += 1
                    elif s not in self.returned:
                        self.returned.add(s)
                        self.fb_ret[self.first_bucket[s]] += 1
        if len(waiting) < 2:
            return list(range(len(waiting)))
        c, d, sc, bs, e = self.c, self.d, self.sess_cached, self.block_size, self.e
        so, bk_sum, bk_n = self.sess_out, self.bk_sum, self.bk_n
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = sc.get(s, 0) * bs if s is not None else 0
            if cached > w.prompt_tokens:
                cached = w.prompt_tokens
            cost = w.prompt_tokens - (1.0 + e) * cached
            b = min(w.prompt_tokens // 2048, 7)
            pred = bk_sum[b] / bk_n[b]
            h = so.get(s) if s is not None else None
            if h is not None:
                pred = 0.5 * pred + 0.5 * h
            keys.append((w.first_seen + c * cost + d * bs * pred, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {
            "bucket_mean_out_blocks": [round(s / n, 1) for s, n in zip(self.bk_sum, self.bk_n)],
            "bucket_n": self.bk_n,
            "turn_n": self.turn_n, "turn_ret": self.turn_ret,
            "first_turn_bucket_n": self.fb_n, "first_turn_bucket_returned": self.fb_ret,
            "sessions_with_history": len(self.sess_out),
        }
