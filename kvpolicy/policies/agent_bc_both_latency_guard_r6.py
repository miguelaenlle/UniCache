"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks in
LRU order, skipping blocks of sessions that have a request waiting.
Admission: smallest estimated uncached prompt first, with aging so that no
request waits much longer than under FCFS.
"""
from collections import Counter

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.22  # one ms of waiting offsets this many prompt tokens
UNC_WEIGHT = 1.0  # size = mix of uncached tokens (compute) and prompt tokens (KV)
PREEMPTED_BONUS = 1e9  # preempted requests already have a first token: resume them first
SLOW_GAP_MS = 180000.0  # sessions that came back slower than this are evicted early
EXPIRE_MS = 1e12  # multi-turn blocks idle longer than this are evicted early (off: did not help)
SHARED_HITS = 2  # prompt blocks reused this often are evicted last


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # output blocks: never reused
        self.idle = {}  # insertion-ordered: oldest idle first
        self.sess_blocks = Counter()  # session -> cached prompt blocks
        self.protected = set()  # sessions with a waiting request
        self.c = Counter()
        self.seen_pre = set()
        self.idle_lo = {}  # prompt blocks never reused, of single-request sessions
        self.idle_sh = {}  # prompt blocks shared by several requests
        self.idle_slow = {}  # prompt blocks of sessions whose last turn came back slowly
        self.sess_gap = {}  # session -> ms between its previous turn ending and the next arriving
        self.sess_reqs = Counter()  # session -> requests seen
        self.seen_req = set()
        self.last_idle = {}

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        self.last_idle[block.session] = now
        if block.is_output:
            self.idle_out[block.id] = block
        elif block.hits < SHARED_HITS and self.sess_gap.get(block.session, 0) >= SLOW_GAP_MS:
            self.idle_slow[block.id] = block
        elif block.hits == 0 and self.sess_reqs.get(block.session, 0) < 2:
            self.idle_lo[block.id] = block
        elif block.hits >= SHARED_HITS:
            self.idle_sh[block.id] = block
        else:
            self.idle[block.id] = block

    def on_hit(self, block, now, was_idle):
        if was_idle:
            self.c["hit_lo" if block.id in self.idle_lo else "hit_hi"] += 1
        self.idle.pop(block.id, None)
        self.idle_lo.pop(block.id, None)
        self.idle_sh.pop(block.id, None)
        self.idle_slow.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_lo.pop(block.id, None)
        self.idle_sh.pop(block.id, None)
        self.idle_slow.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_blocks[s] -= 1
            if self.sess_blocks[s] <= 0:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            out.append(bid)
            if len(out) == n:
                return out
        prot = self.protected
        skipped = []
        cutoff = now - EXPIRE_MS
        for bid, b in self.idle_slow.items():
            if b.session in prot:
                skipped.append(bid)
                continue
            out.append(bid)
            if len(out) == n:
                return out
        # multi-turn blocks idle past the usual return gap: their session is likely slow
        for bid, b in self.idle.items():
            if b.idle_since >= cutoff:
                break
            if b.session in prot:
                skipped.append(bid)
                continue
            out.append(bid)
            if len(out) == n:
                return out
        for tier in (self.idle_lo, self.idle, self.idle_sh):
            for bid, b in tier.items():
                if tier is self.idle and b.idle_since < cutoff:
                    continue
                if b.session in prot:
                    skipped.append(bid)
                    continue
                out.append(bid)
                if len(out) == n:
                    return out
        for bid in skipped:
            out.append(bid)
            if len(out) == n:
                break
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        sb = self.sess_blocks
        bs = self.block_size
        self.protected = {w.session for w in waiting if w.session is not None}
        keys = []
        c = self.c
        c["passes"] += 1
        if running < 32:
            c["passes_lt32"] += 1
        c["running_sum"] += running
        for i, w in enumerate(waiting):
            if w.request not in self.seen_req:
                self.seen_req.add(w.request)
                self.sess_reqs[w.session] += 1
                li = self.last_idle.get(w.session)
                if li is not None:
                    self.sess_gap[w.session] = w.first_seen - li
                    g = (w.first_seen - li) / 1000.0
                    b = "gap<5s" if g < 5 else "gap<20s" if g < 20 else "gap<60s" if g < 60 else "gap<180s" if g < 180 else "gap>=180s"
                    c[b] += 1
                    c["kept_" + b] += sb.get(w.session, 0)
                    c["prompt_" + b] += w.prompt_tokens // bs
            if w.preempted:
                c["preempted_waiting_passes"] += 1
                if w.request not in self.seen_pre:
                    self.seen_pre.add(w.request)
                    c["preempted_reqs"] += 1
                    c["preempted_tokens"] += w.prompt_tokens
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            unc = w.prompt_tokens - min(cached, w.prompt_tokens)
            size = UNC_WEIGHT * unc + (1 - UNC_WEIGHT) * w.prompt_tokens
            key = size - (now - w.first_seen) * AGE_TOKENS_PER_MS
            if w.preempted:
                key -= PREEMPTED_BONUS
            keys.append((key, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return dict(self.c)
