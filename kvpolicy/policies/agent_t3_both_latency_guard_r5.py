"""Eviction: generated-token blocks first (never reused), then prompt blocks never
reused, then reused prompt blocks; least recently used within each class.

Admission: shortest predicted job first with aging. A request's job is mostly its
decode length; a follow-up turn's output length is predicted from its session's
previous turn (correlation ~0.55), a first turn gets the running mean."""
import heapq
from itertools import islice
from operator import itemgetter

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, aging=None, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}   # idle output blocks, oldest first
        self.cold = {}  # idle prompt blocks never hit
        self.hot = {}   # idle prompt blocks hit once
        self.hot2 = {}  # idle prompt blocks hit more than once
        # each prompt queue maps id -> eviction key, oldest key first
        self.outn = {}          # request -> output blocks cached so far
        self.req_sess = {}      # request -> session
        self.out_sum = {}       # session -> output blocks of its finished turns
        self.sess_done = {}     # session -> finished turns
        self.req_bin = {}       # request -> prompt-length bin
        self.bin_sum = [0.0] * 5  # output blocks of finished requests, by prompt bin
        self.bin_n = [0] * 5
        self.ev_hash, self.ev_cnt, self.re_cnt = {}, {}, {}
        self.sum_out = 0
        self.n_out = 0
        self.aging = 0.3 if aging is None else aging  # predicted blocks worth 1 s of waiting
        self.deadline = 13000.0  # ms waited after which a request goes first
        self.hot_bonus = 30000.0  # ms of extra life for a prompt block reused once
        self.hot_bonus2 = 60000.0  # ... reused more than once

    # ---- cache ----
    def on_cached(self, block, now):
        c = self.ev_hash.pop(block.hash, None)
        if c is not None:
            self.re_cnt[c] = self.re_cnt.get(c, 0) + 1
        if block.is_output:
            r = block.request
            self.outn[r] = self.outn.get(r, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = None
            r = block.request
            n = self.outn.pop(r, None)
            if n is not None:  # first idle output block of a finished request
                self.sum_out += n
                self.n_out += 1
                b = self.req_bin.pop(r, None)
                if b is not None:
                    self.bin_sum[b] += n
                    self.bin_n[b] += 1
                s = self.req_sess.get(r)
                if s is not None:
                    self.out_sum[s] = self.out_sum.get(s, 0) + n
                    self.sess_done[s] = self.sess_done.get(s, 0) + 1
        elif block.hits or self.sess_done.get(block.session, 0) > 1:
            if block.hits <= 1:
                self.hot[block.id] = now + self.hot_bonus
            else:
                self.hot2[block.id] = now + self.hot_bonus2
        else:
            self.cold[block.id] = now

    def on_hit(self, block, now, was_idle):
        self.out.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.hot.pop(block.id, None)
        self.hot2.pop(block.id, None)

    def _cls(self, block, now):
        h = min(block.hits, 3)
        d = block.depth
        db = 0 if d < 8 else 1 if d < 32 else 2 if d < 64 else 3
        a = now - (block.idle_since or now)
        ab = 0 if a < 3e4 else 1 if a < 1e5 else 2 if a < 3e5 else 3
        return "h%d d%d a%d" % (h, db, ab)

    def on_evicted(self, block, now):
        if not block.is_output:
            c = self._cls(block, now)
            self.ev_hash[block.hash] = c
            self.ev_cnt[c] = self.ev_cnt.get(c, 0) + 1
        self.out.pop(block.id, None)
        self.cold.pop(block.id, None)
        self.hot.pop(block.id, None)
        self.hot2.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        # merge the prompt queues, each ordered by its key (idle time, plus a
        # bonus for blocks that have been reused)
        merged = heapq.merge(self.cold.items(), self.hot.items(), self.hot2.items(), key=itemgetter(1))
        victims.extend(bid for bid, _ in islice(merged, n - len(victims)))
        return victims

    # ---- queue ----
    def _note(self, w):
        if w.request not in self.req_sess:
            self.req_sess[w.request] = w.session
            p = w.prompt_tokens
            self.req_bin[w.request] = 0 if p < 256 else 1 if p < 512 else 2 if p < 1024 else 3 if p < 2048 else 4

    def order(self, waiting, running, now):
        if len(waiting) < 2:
            if waiting:
                self._note(waiting[0])
            return list(range(len(waiting)))
        gmean = self.sum_out / self.n_out if self.n_out else 14.0
        out_sum, sess_done, aging, deadline = self.out_sum, self.sess_done, self.aging, self.deadline
        bin_sum, bin_n, req_bin = self.bin_sum, self.bin_n, self.req_bin
        keys = []
        for i, w in enumerate(waiting):
            self._note(w)
            b = req_bin.get(w.request)
            # shrink the prompt-bin mean towards the global mean
            mean = gmean if b is None else (bin_sum[b] + 20 * gmean) / (bin_n[b] + 20)
            if w.preempted:
                keys.append((-1e18, i))
                continue
            waited = now - w.first_seen
            if waited > deadline:  # protect the tail: oldest first
                keys.append((-1e9 - waited, i))
                continue
            # the session's earlier turns, shrunk towards the mean
            # (one turn weighs 0.55, as the turn-to-turn correlation)
            k = sess_done.get(w.session, 0)
            pred = (out_sum.get(w.session, 0) + 0.8 * mean) / (k + 0.8)
            keys.append((pred - aging * waited / 1000.0, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"evicted/recomputed": {c: [n, self.re_cnt.get(c, 0)] for c, n in sorted(self.ev_cnt.items())},
                "mean_out_blocks": self.sum_out / max(1, self.n_out), "finished": self.n_out}
