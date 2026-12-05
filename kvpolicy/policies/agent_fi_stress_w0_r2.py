"""Joint policy: output blocks evicted first, then prompt blocks least recently
used, sparing blocks of sessions that have a request waiting in the queue;
admission by estimated uncached prefill work (shortest first) with aging."""
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE_TOKENS_PER_MS = 1.75  # waiting 1 s offsets 1,750 tokens of prefill
    SPARE_WAITING = False     # sparing queued sessions' blocks did not help
    OUT_WEIGHT = 1.0         # prefill tokens charged per expected output token

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # idle output blocks, oldest first
        self.idle = {}       # idle prompt blocks, oldest first: id -> session
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks
        self.waiting_sessions = set()        # sessions seen in the last queue
        self.n_order = 0
        self.n_reorder = 0
        self.n_spared = 0
        # output length per request (in blocks), summed per session
        self.req_out = {}                    # request -> (session, output blocks)
        self.sess_out = defaultdict(lambda: [0, 0])  # session -> [blocks, requests]
        self.all_out = [0, 0]

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            if r not in self.req_out:
                self.req_out[r] = 0
                self.all_out[1] += 1
                if block.session is not None:
                    self.sess_out[block.session][1] += 1
            self.req_out[r] += 1
            self.all_out[0] += 1
            if block.session is not None:
                self.sess_out[block.session][0] += 1
        elif block.session is not None:
            self.sess_blocks[block.session] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
        else:
            self.idle[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_blocks[s] -= 1
            if self.sess_blocks[s] <= 0:
                del self.sess_blocks[s]

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        ws = self.waiting_sessions if self.SPARE_WAITING else ()
        spared = []
        for bid, s in self.idle.items():
            if len(victims) >= n:
                return victims
            if s is not None and s in ws:
                spared.append(bid)
            else:
                victims.append(bid)
        for bid in spared:
            if len(victims) >= n:
                break
            self.n_spared += 1
            victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs, sb, age = self.block_size, self.sess_blocks, self.AGE_TOKENS_PER_MS
        so, ow = self.sess_out, self.OUT_WEIGHT * bs
        gb, gn = self.all_out
        gmean = gb / gn if gn else 0.0

        def score(i):
            w = waiting[i]
            if w.preempted:
                return -1e18
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - cached, 0)
            if ow:
                o = so.get(w.session) if w.session is not None else None
                est = (o[0] + gmean) / (o[1] + 1) if o else gmean
                work += ow * est
            return work - age * (now - w.first_seen)

        res = sorted(range(len(waiting)), key=score)
        if res != list(range(len(waiting))):
            self.n_reorder += 1
        return res

    def stats(self):
        return {"orders": self.n_order, "reordered": self.n_reorder,
                "spared_fallback": self.n_spared,
                "out_blocks_mean": self.all_out[0] / max(self.all_out[1], 1),
                "out_requests": self.all_out[1],
                "sessions_cached": len(self.sess_blocks)}
