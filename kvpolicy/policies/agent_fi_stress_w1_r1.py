"""Joint policy: output blocks evicted first, prompt blocks LRU but sparing
sessions with a waiting request; admission by shortest estimated uncached
prompt first, with aging so long prompts are not starved."""
from collections import defaultdict

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 0.1    # one ms of waiting offsets this many uncached tokens
OUT_WEIGHT = 0.0           # weight of a session's expected output blocks (hurt when > 0)
FOOTPRINT_WEIGHT = -0.1    # weight of total prompt length: favours big cached prompts
PREEMPT_BONUS = 0.0        # extra priority for preempted requests (no effect seen)
SPARE = True               # spare idle blocks of sessions that have a waiting request
SINGLE_TIER = False       # evict one-turn sessions first (hurt)


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}     # insertion-ordered: oldest idle first
        self.prompt_idle = {}  # id -> session
        self.single_idle = {}  # same, for sessions seen for one turn only
        self.turns = {}
        self.last_req = {}
        self.sess_blocks = defaultdict(int)  # cached prompt blocks per session
        self.waiting_sessions = set()
        self.spared = 0
        self.hit_out = [0, 0]
        self.hit_depth = [0] * 10
        self.gap_hist = [0] * 10
        self.ev_hits = [0] * 4
        self.seen = set()
        self.last_end = {}
        self.new_sess = 0
        self.n_preempted = 0
        self.req_out = defaultdict(int)  # output blocks per running request
        self.sess_out = {}               # estimated output blocks per session
        self.glob_out = 10.0

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.req_out[block.request] += 1
        elif block.session is not None:
            self.sess_blocks[block.session] += 1
            if self.last_req.get(block.session) != block.request:
                self.last_req[block.session] = block.request
                self.turns[block.session] = self.turns.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.last_end[block.session] = now
        if block.is_output:
            c = self.req_out.pop(block.request, None)
            if c is not None:
                old = self.sess_out.get(block.session)
                self.sess_out[block.session] = c if old is None else 0.5 * (old + c)
                self.glob_out = 0.98 * self.glob_out + 0.02 * c
        if block.is_output or block.session is None:
            self.out_idle[block.id] = None
        elif SINGLE_TIER and self.turns.get(block.session, 0) <= 1:
            self.single_idle[block.id] = block.session
        else:
            self.prompt_idle[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.hit_out[block.is_output] += 1
        self.hit_depth[min(block.depth // 64, 9)] += 1
        if block.hits == 0 and block.idle_since is not None:
            self.gap_hist[min(int((now - block.idle_since) // 10000), 9)] += 1
        self.out_idle.pop(block.id, None)
        self.single_idle.pop(block.id, None)
        self.prompt_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.ev_hits[min(block.hits, 3)] += 1
        self.out_idle.pop(block.id, None)
        self.single_idle.pop(block.id, None)
        self.prompt_idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            c = self.sess_blocks[block.session] - 1
            if c > 0:
                self.sess_blocks[block.session] = c
            else:
                self.sess_blocks.pop(block.session, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        ws = self.waiting_sessions
        skipped = []
        for tier in (self.single_idle, self.prompt_idle):
            for bid, sess in tier.items():
                if len(victims) >= n:
                    break
                if SPARE and sess is not None and sess in ws:
                    skipped.append(bid)
                    if len(skipped) > 4 * n + 2000:
                        break
                    continue
                victims.append(bid)
        if len(victims) < n:
            self.spared += 1
            # sacrifice the sessions that will be admitted last first
            pi, si = self.prompt_idle, self.single_idle
            skipped.sort(key=lambda b: -ws.get(pi.get(b, si.get(b)), 0))
            victims.extend(skipped[: n - len(victims)])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session: i for i, w in enumerate(waiting)}
        seen, le = self.seen, self.last_end
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                t = le.get(w.session)
                if t is None:
                    self.new_sess += 1
                else:
                    self.gap_hist[min(int((now - t) // 5000), 9)] += 1
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        bs = self.block_size
        sb, so, go = self.sess_blocks, self.sess_out, self.glob_out

        def score(i):
            w = waiting[i]
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(w.prompt_tokens - cached, 0)
            cost += OUT_WEIGHT * so.get(w.session, go) + FOOTPRINT_WEIGHT * w.prompt_tokens
            if w.preempted:
                self.n_preempted += 1
                cost -= PREEMPT_BONUS
            return cost - AGE_TOKENS_PER_MS * (now - w.first_seen)

        out = sorted(range(len(waiting)), key=score)
        self.waiting_sessions = {waiting[i].session: r for r, i in enumerate(out)}
        return out

    def stats(self):
        return {"spared_fallbacks": self.spared, "hit_out": self.hit_out,
                "hit_depth64": self.hit_depth, "new_sess": self.new_sess, "n_sess": len(self.last_end), "return_gap5s": self.gap_hist,
                "evicted_by_hits": self.ev_hits, "sessions": len(self.sess_blocks), "glob_out": self.glob_out, "preempted_seen": self.n_preempted}
