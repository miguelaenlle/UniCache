"""Joint policy: evict generated-token blocks first, then least recently used
prompt blocks; admit waiting requests shortest-predicted-job first, with aging.

A request's predicted cost is its predicted output length plus its prompt
tokens not expected to be cached, scaled to decode-pass units. Output length
is predicted from the session's earlier turns (mostly the last one); a
session's first request uses the mean over first turns of similar prompt
length."""
import heapq
from collections import defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base

PREFILL_PER_PASS = 200.0 # uncached prompt tokens that cost about one decode pass
AGE_PER_MS = 0.006       # predicted passes forgiven per ms waited
STARVE_MS = 40000.0      # past this wait a request goes ahead of all others, oldest first
W_LAST = 0.5            # weight of the session's last output in its prediction
KEEP_MS = 360000.0        # extra idle time granted to blocks of sessions with TURN_CAP+ turns
TURN_CAP = 16             # protection grows linearly with the session's finished turns


def _bucket(tokens):
    b = 0
    while tokens >= 256 and b < 6:
        tokens >>= 1
        b += 1
    return b


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # insertion-ordered idle output blocks
        self.idle = {}       # insertion-ordered idle prompt blocks: oldest first
        self.out_blocks = defaultdict(int)  # running request -> output blocks so far
        self.done = set()
        self.sess_out = {}   # session -> [sum tokens, count, last tokens]
        self.req_info = {}   # request -> (first turn?, prompt bucket)
        self.prior = defaultdict(lambda: [200.0, 1])  # (first turn?, bucket) -> [sum, count]
        self.resident = defaultdict(set)    # session -> depths of resident prompt blocks
        self.err = [0.0, 0.0, 0]
        self.calls = 0
        self.run_hist = [0] * 9
        self.gap_hist = [0] * 20
        self.ev_hist = [0] * 20
        self.heap = []
        self.seq = 0

    # ---- output-length prediction ----
    def _finish(self, r, s):
        self.done.add(r)
        tok = self.out_blocks.pop(r, 0) * self.block_size + self.block_size // 2
        info = self.req_info.pop(r, None)
        p = self._predict(s, info) if info else None
        if p is not None:
            self.err[0] += abs(p - tok)
            self.err[2] += 1
        if info:
            pr = self.prior[info]
            pr[0] += tok
            pr[1] += 1
        if s is not None:
            so = self.sess_out.get(s)
            if so is None:
                self.sess_out[s] = [tok, 1, tok]
            else:
                so[0] += tok
                so[1] += 1
                so[2] = tok

    def _predict(self, s, info):
        so = self.sess_out.get(s) if s is not None else None
        if so:
            return W_LAST * so[2] + (1 - W_LAST) * so[0] / so[1]
        pr = self.prior[info]
        return pr[0] / pr[1]

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] += 1
        elif block.session is not None:
            self.resident[block.session].add(block.depth)

    def on_idle(self, block, now):
        r = block.request
        if r not in self.done:
            self._finish(r, block.session)
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            so = self.sess_out.get(block.session) if block.session is not None else None
            turns = so[1] if so else 0
            p = min(turns, TURN_CAP) / TURN_CAP
            self.seq += 1
            self.idle[block.id] = block.stamp
            heapq.heappush(self.heap, (now + KEEP_MS * p, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if was_idle and block.idle_since is not None:
            self.gap_hist[min(int((now - block.idle_since) // 5000), 19)] += 1
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            self.resident[block.session].add(block.depth)

    def on_evicted(self, block, now):
        if block.idle_since is not None and not block.is_output:
            self.ev_hist[min(int((now - block.idle_since) // 5000), 19)] += 1
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            self.resident[block.session].discard(block.depth)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        heap, idle = self.heap, self.idle
        while heap and len(v) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                v.append(bid)
        return v

    # ---- queue ----
    def _cached_prefix(self, session):
        res = self.resident.get(session)
        if not res:
            return 0
        d = 0
        while d in res:
            d += 1
        return d * self.block_size

    def order(self, waiting, running, now):
        self.calls += 1
        if waiting:
            self.run_hist[min(running, 32) // 4] += 1
        req_info = self.req_info
        keys = []
        for i, w in enumerate(waiting):
            info = req_info.get(w.request)
            if info is None:
                info = (w.session not in self.sess_out, _bucket(w.prompt_tokens))
                req_info[w.request] = info
            if w.preempted:
                keys.append((-1e18, i))
                continue
            if now - w.first_seen > STARVE_MS:
                keys.append((w.first_seen - 1e15, i))
                continue
            out = self._predict(w.session, info)
            cached = self._cached_prefix(w.session) if w.session is not None else 0
            unc = max(w.prompt_tokens - cached, 0)
            keys.append((out + unc / PREFILL_PER_PASS - AGE_PER_MS * (now - w.first_seen), i))
        if len(keys) <= 1:
            return list(range(len(waiting)))
        keys.sort()
        return [i for _, i in keys]

    def _slen(self):
        h = [0] * 41
        for so in self.sess_out.values():
            h[min(so[1], 40)] += 1
        return h

    def stats(self):
        return {
            "calls": self.calls,
            "running_when_waiting_by4": self.run_hist,
            "session_len_hist": self._slen(),
            "rehit_gap_5s": self.gap_hist,
            "evict_age_5s": self.ev_hist,
            "requests_done": len(self.done),
            "sessions": len(self.sess_out),
            "pred_abs_err": self.err[0] / max(self.err[2], 1),
            "n_err": self.err[2],
            "prior": {str(k): round(v[0] / v[1]) for k, v in sorted(self.prior.items())},
            "prior_n": {str(k): v[1] for k, v in sorted(self.prior.items())},
        }
