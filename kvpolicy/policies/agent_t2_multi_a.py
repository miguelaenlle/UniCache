"""Evict generated-token blocks before any prompt block; otherwise LRU with a
time bonus proportional to an online estimate of P(block is reused | state).

Output blocks are never reused (a follow-up prompt does not contain generated
text), so dropping them first frees room for free. Prompt blocks are ordered by
the time they turned idle plus p_reuse(p-key) * SCALE_MS, and the p-key is
state#depth bucket#hits bucket#refetch flag,
where the state of a session is fixed once per request when its prompt blocks
turn idle:
  turn 1:  ("t1", hit-prefix bucket, prompt-length bucket)
  turn N:  ("N", requests-so-far bucket)
the depth bucket is the block's own depth (0-15 .. 128+), so shared heads
and unique tails of the same prompt learn separate rates, and the hits bucket
(h0 / h1 / h2+) is the block's hit count when it turns idle, so blocks already
reused by other sessions learn apart from ones never reused. The refetch flag
is "g" if the block's hash was recomputed after an eviction before (a proven
duplicate; bounded list of the last 50k such hashes), else "n".
p_reuse = (reuses + 1) / (entries + 3), capped at 1, learned online per p-key:
an entry is a prompt block turning idle with that key, a reuse is a hit on an
idle block with that key or a refetch of an evicted one (by any session). Blocks
with no session get no bonus. For turn-N p-keys the bonus is raised to
p_reuse * min(2 * the creating session's largest gap, 300 s) when that is larger.
Within one release chain (tail to head) the head
never ranks below the tail. Ties break by idle order. Prompt blocks whose p-key
has >= 50 entries and p_reuse < 0.05 go to the output tier, unless their chain
tail is still in tier 1.

When a session starts a new request, its prompt blocks that turned idle since
its previous request began and were not matched by the new prompt (still idle)
are dead: later prompts of the session extend the new one. They are re-keyed
into the output tier (0, now), FIFO with output blocks. A session that has
gone quiet is treated as ended: at the first prompt-block idle of each request
(once the session has an observed gap between requests), a deadline of
now + max(60 s, 4 * the session's largest gap) is queued; when it pops it is
re-checked against the session's latest prompt-block idle and pushed back if
that moved; once it passes with no new request from the session, its still-idle
prompt blocks of that request are demoted the same way (checked at the start of
select_victims). Session-return counts
(p_hat) and the learned mean reuse gap per p-key (idle time before an idle
hit or before eviction for a refetched ghost, each capped at 600 s; prior 30 s
with weight 5) are kept for stats only.

stats() also measures the traffic: evictions by kind, prompt blocks recomputed
after eviction (via a bounded ghost list), reuse gaps/depths of hits, requests
per session, eviction age / refetches by tier, repeat refetches, p_hat per state, and regret
(evictions / refetches) per state, per turn-1 hit bucket and, for turn-1
states, per block hit bucket; demoted blocks later hit or refetched; quiet
deadlines fired / blocks demoted / sessions that returned after one fired; and
the ratio of each inter-request gap to the session's max gap before it.
"""
import heapq
from collections import OrderedDict

from kvpolicy.policies._heap import HeapPolicy

GHOST_CAP = 50000
REFETCHED_CAP = 50000
DEMOTED_HASH_CAP = 50000
SCALE_MS = 150_000
GAP_SAMPLE_MAX = 600_000
GAP_PRIOR_MS = 30_000
GAP_PRIOR_W = 5

# session record fields
LAST_REQ, NREQ, MIN_D, MAX_D, STATE, PENDING, FIN_REQ, LAST_IDLE, MAXGAP, SCHED = range(10)
QUIET_FLOOR_MS = 60_000
QUIET_MULT = 4
EXT_MULT = 2
EXT_CAP_MS = 300_000
DEAD_P = 0.05
DEAD_MIN_ENT = 50


def ratio_bucket(r):
    if r < 1:
        return "<1"
    if r < 2:
        return "1-2"
    if r < 4:
        return "2-4"
    if r < 8:
        return "4-8"
    return "8+"


def nreq_bucket(n):
    if n <= 1:
        return "1"
    if n == 2:
        return "2"
    if n <= 5:
        return "3-5"
    if n <= 20:
        return "6-20"
    return "21+"


def hit_bucket(d):
    if d <= 0:
        return "0"
    if d < 16:
        return "1-15"
    if d < 64:
        return "16-63"
    return "64+"


def len_bucket(d):
    if d < 32:
        return "<32"
    if d < 128:
        return "32-127"
    if d < 256:
        return "128-255"
    return "256+"


def gap_bucket(ms):
    s = ms / 1000.0
    if s < 10:
        return "lt10s"
    if s < 60:
        return "10-60s"
    if s < 300:
        return "60-300s"
    return "gt300s"


def hits_bucket(h):
    if h == 0:
        return "0"
    if h == 1:
        return "1"
    if h <= 5:
        return "2-5"
    return "6+"


def depth_bucket(d):
    if d < 16:
        return "0-15"
    if d < 64:
        return "16-63"
    if d < 256:
        return "64-255"
    return "256+"


def hbucket(h):
    if h == 0:
        return "h0"
    if h == 1:
        return "h1"
    return "h2+"


def dbucket(d):
    if d < 16:
        return "0-15"
    if d < 32:
        return "16-31"
    if d < 64:
        return "32-63"
    if d < 128:
        return "64-127"
    return "128+"


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size, **params)
        self.ghost = OrderedDict()  # hash -> (evict_time, depth, hits, session is None, state, age bucket, p-key, idle_since)
        self.sess = {}  # session -> [last_req, nreq, min_depth, max_depth, state, pending, finalized_req, last_idle, max_gap, sched]
        self.quiet = []  # heap of (deadline, seq, session, nreq)
        self.quiet_fired_sess = set()  # sessions whose quiet deadline fired and that have not returned since
        self.binfo = {}  # idle prompt block id -> p-key "state#depth bucket#hits bucket" ("" if no session)
        self.visits = {}  # state -> finalized requests in that state
        self.returns = {}  # state -> of those, how many were followed by another request
        self.ent = {}  # p-key -> prompt blocks that turned idle with that p-key
        self.reu = {}  # p-key -> idle hits + ghost refetches of blocks with that p-key
        self.gsum = {}  # p-key -> summed reuse gap (ms) over idle hits + ghost refetches
        self.gcnt = {}  # p-key -> number of gaps in gsum
        self.refetched = OrderedDict()  # hashes recomputed after an eviction (oldest first)
        self.rel = {}  # session -> [(block id, stamp)] prompt blocks idled since its current request began
        self.demoted_ids = set()  # demoted block ids still cached
        self.demoted_hashes = OrderedDict()  # hashes of demoted blocks that were evicted (oldest first)
        self.ext_ids = set()  # idle block ids whose last key was extended by the session's max gap
        self.ext_hashes = OrderedDict()  # hashes of extended blocks that were evicted (oldest first)
        self.dead_ids = set()  # idle block ids demoted by the dead p-key rule
        self.dead_hashes = OrderedDict()  # hashes of dead-rule blocks that were evicted (oldest first)
        self.last_idle_t, self.last_idle_depth, self.last_idle_bonus = -1, -1, 0.0
        self.last_idle_tier = 0
        self.c = {
            "tier_inherited": 0,
            "evict_output": 0,
            "evict_prompt": 0,
            "refetch": 0,
            "refetch_t1": 0,
            "refetch_tN": 0,
            "refetch_nosession": 0,
            "refetch_repeat": 0,
            "hits_by_session_none": 0,
            "hits_with_session": 0,
            "blocks_cached_nosession": 0,
            "demoted": 0,
            "demoted_hit": 0,
            "demoted_refetch": 0,
            "quiet_fired": 0,
            "quiet_demoted": 0,
            "quiet_returned": 0,
            "ext_blocks": 0,
            "ext_refetch": 0,
            "dead_blocks": 0,
            "dead_hit": 0,
            "dead_refetch": 0,
        }
        self.h = {
            "refetch_gap_s": {},
            "refetch_gap_t1": {},
            "refetch_gap_tN": {},
            "refetch_hits": {},
            "refetch_depth": {},
            "hit_reuse_gap_s": {},
            "hit_depth": {},
            "evict_age_t1": {},
            "evict_age_tN": {},
            "refetch_age_t1": {},
            "refetch_age_tN": {},
            "evict_state": {},
            "refetch_state": {},
            "evict_t1hit": {},
            "refetch_t1hit": {},
            "evict_hits": {},  # t1 states only, by the block's hit bucket
            "refetch_hits_t1": {},
            "gap_ratio": {},  # gap before a new request / session's max gap so far
        }

    def _bump(self, name, bucket):
        d = self.h[name]
        d[bucket] = d.get(bucket, 0) + 1

    def _p_hat(self, state):
        return (self.returns.get(state, 0) + 1) / (self.visits.get(state, 0) + 5)

    def _p_reuse(self, state):
        p = (self.reu.get(state, 0) + 1) / (self.ent.get(state, 0) + 3)
        return p if p < 1.0 else 1.0

    def _add_gap(self, pkey, ms):
        if ms > GAP_SAMPLE_MAX:
            ms = GAP_SAMPLE_MAX
        self.gsum[pkey] = self.gsum.get(pkey, 0.0) + ms
        self.gcnt[pkey] = self.gcnt.get(pkey, 0) + 1

    def _gap(self, pkey):
        return (self.gsum.get(pkey, 0.0) + GAP_PRIOR_MS * GAP_PRIOR_W) / (self.gcnt.get(pkey, 0) + GAP_PRIOR_W)

    def _bonus(self, pkey):
        return self._p_reuse(pkey) * SCALE_MS

    def _state_of(self, s):
        if s[NREQ] <= 1:
            lo = s[MIN_D] if s[MIN_D] is not None else 0
            hi = s[MAX_D] if s[MAX_D] is not None else 0
            return "t1|" + hit_bucket(lo) + "|" + len_bucket(hi)
        return "N|" + nreq_bucket(s[NREQ])

    def _finalize(self, s):
        if s[FIN_REQ] == s[LAST_REQ]:
            return
        state = self._state_of(s)
        self.visits[state] = self.visits.get(state, 0) + 1
        s[STATE] = state
        s[PENDING] = s[LAST_REQ]
        s[FIN_REQ] = s[LAST_REQ]

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        pkey = self.binfo.get(block.id, "")
        bonus = self._bonus(pkey) if pkey else 0.0
        extended = False
        if pkey.startswith("N") and block.session is not None:
            s = self.sess.get(block.session)
            if s is not None and s[MAXGAP] is not None:
                ext = self._p_reuse(pkey) * min(EXT_MULT * s[MAXGAP], EXT_CAP_MS)
                if ext > bonus:
                    bonus = ext
                    extended = True
                    self.c["ext_blocks"] += 1
        if extended:
            self.ext_ids.add(block.id)
        else:
            self.ext_ids.discard(block.id)
        in_chain = now == self.last_idle_t and block.depth == self.last_idle_depth - 1
        if in_chain:
            # same release chain (tail to head): never rank head below tail
            if self.last_idle_bonus > bonus:
                self.c["tier_inherited"] += 1
                bonus = self.last_idle_bonus
        if (pkey and not (in_chain and self.last_idle_tier == 1)
                and self.ent.get(pkey, 0) >= DEAD_MIN_ENT and self._p_reuse(pkey) < DEAD_P):
            # proven-dead class: output tier, so the block above in the chain may follow
            self.dead_ids.add(block.id)
            self.c["dead_blocks"] += 1
            self.last_idle_t, self.last_idle_depth, self.last_idle_bonus = now, block.depth, 0.0
            self.last_idle_tier = 0
            return (0, now)
        self.dead_ids.discard(block.id)
        self.last_idle_t, self.last_idle_depth, self.last_idle_bonus = now, block.depth, bonus
        self.last_idle_tier = 1
        return (1, now + bonus)

    def on_cached(self, block, now):
        if block.session is None:
            self.c["blocks_cached_nosession"] += 1
        else:
            s = self.sess.get(block.session)
            if s is None:
                s = [block.request, 1, None, None, None, None, None, None, None, None]
                self.sess[block.session] = s
            elif block.request != s[LAST_REQ]:
                if s[LAST_IDLE] is not None:
                    gap = now - s[LAST_IDLE]
                    mg = s[MAXGAP]
                    if mg is not None:
                        r = gap / mg if mg > 0 else (8.0 if gap > 0 else 0.0)
                        self._bump("gap_ratio", ratio_bucket(r))
                    if block.session in self.quiet_fired_sess:
                        self.quiet_fired_sess.discard(block.session)
                        self.c["quiet_returned"] += 1
                    s[MAXGAP] = gap if mg is None or gap > mg else mg
                # unmatched idle blocks of the previous request are dead: demote to output tier
                idle = self.idle
                for bid, st in self.rel.get(block.session, ()):
                    if idle.get(bid) == st:
                        self.seq += 1
                        heapq.heappush(self.heap, ((0, now), self.seq, bid, st))
                        self.demoted_ids.add(bid)
                        self.c["demoted"] += 1
                self.rel[block.session] = []
                if s[PENDING] is not None:
                    st = s[STATE]
                    self.returns[st] = self.returns.get(st, 0) + 1
                    s[PENDING] = None
                s[LAST_REQ] = block.request
                s[NREQ] += 1
                s[MIN_D] = None
                s[MAX_D] = None
            if not block.is_output and block.request == s[LAST_REQ]:
                d = block.depth
                if s[MIN_D] is None or d < s[MIN_D]:
                    s[MIN_D] = d
                if s[MAX_D] is None or d > s[MAX_D]:
                    s[MAX_D] = d
        g = self.ghost.pop(block.hash, None)
        if g is not None:
            evict_time, depth, hits, nosession, state, age, pkey, idle_since = g
            tierN = state.startswith("N")
            self.c["refetch"] += 1
            self.c["refetch_tN" if tierN else "refetch_t1"] += 1
            if self.demoted_hashes.pop(block.hash, 0) is None:
                self.c["demoted_refetch"] += 1
            if self.ext_hashes.pop(block.hash, 0) is None:
                self.c["ext_refetch"] += 1
            if self.dead_hashes.pop(block.hash, 0) is None:
                self.c["dead_refetch"] += 1
            refetched = self.refetched
            if block.hash in refetched:
                self.c["refetch_repeat"] += 1
                refetched.move_to_end(block.hash)
            else:
                refetched[block.hash] = None
                if len(refetched) > REFETCHED_CAP:
                    refetched.popitem(last=False)
            if age is not None:
                self._bump("refetch_age_tN" if tierN else "refetch_age_t1", age)
            if nosession:
                self.c["refetch_nosession"] += 1
            if state:
                self.reu[pkey] = self.reu.get(pkey, 0) + 1
                if idle_since is not None:
                    self._add_gap(pkey, now - idle_since)
                self._bump("refetch_state", state)
                if not tierN:
                    self._bump("refetch_t1hit", state.split("|")[1])
                    self._bump("refetch_hits_t1", hbucket(hits))
            gap = gap_bucket(now - evict_time)
            self._bump("refetch_gap_s", gap)
            self._bump("refetch_gap_tN" if tierN else "refetch_gap_t1", gap)
            self._bump("refetch_hits", hits_bucket(hits))
            self._bump("refetch_depth", depth_bucket(depth))

    def on_idle(self, block, now):
        if not block.is_output:
            state = ""
            if block.session is not None:
                s = self.sess.get(block.session)
                if s is not None:
                    self._finalize(s)
                    state = s[STATE] or self._state_of(s)
            if state:
                flag = "#g" if block.hash in self.refetched else "#n"
                pkey = state + "#" + dbucket(block.depth) + "#" + hbucket(block.hits) + flag
            else:
                pkey = ""
            self.binfo[block.id] = pkey
            if pkey:
                self.ent[pkey] = self.ent.get(pkey, 0) + 1
        super().on_idle(block, now)
        if not block.is_output and block.session is not None:
            rel = self.rel.get(block.session)
            if rel is None:
                rel = self.rel[block.session] = []
            rel.append((block.id, block.stamp))
            s = self.sess.get(block.session)
            if s is not None:
                s[LAST_IDLE] = now
                if s[MAXGAP] is not None and s[SCHED] != s[NREQ]:
                    self.seq += 1
                    deadline = now + max(QUIET_FLOOR_MS, QUIET_MULT * s[MAXGAP])
                    heapq.heappush(self.quiet, (deadline, self.seq, block.session, s[NREQ]))
                    s[SCHED] = s[NREQ]

    def select_victims(self, n, now):
        quiet = self.quiet
        if quiet and quiet[0][0] <= now:
            idle, heap, sess = self.idle, self.heap, self.sess
            while quiet and quiet[0][0] <= now:
                _, _, session, nreq = heapq.heappop(quiet)
                s = sess[session]
                if s[NREQ] != nreq:
                    continue
                # lazy extension: fire only once the session's blocks have been untouched for the whole horizon
                due = s[LAST_IDLE] + max(QUIET_FLOOR_MS, QUIET_MULT * s[MAXGAP])
                if due > now:
                    self.seq += 1
                    heapq.heappush(quiet, (due, self.seq, session, nreq))
                    continue
                self.c["quiet_fired"] += 1
                self.quiet_fired_sess.add(session)
                for bid, st in self.rel.get(session, ()):
                    if idle.get(bid) == st:
                        self.seq += 1
                        heapq.heappush(heap, ((0, now), self.seq, bid, st))
                        self.demoted_ids.add(bid)
                        self.c["quiet_demoted"] += 1
        return super().select_victims(n, now)

    def on_hit(self, block, now, was_idle):
        super().on_hit(block, now, was_idle)
        if block.id in self.demoted_ids:
            self.demoted_ids.discard(block.id)
            if was_idle:
                self.c["demoted_hit"] += 1
        self.ext_ids.discard(block.id)
        if block.id in self.dead_ids:
            self.dead_ids.discard(block.id)
            if was_idle:
                self.c["dead_hit"] += 1
        pkey = self.binfo.pop(block.id, "")
        if was_idle and pkey:
            self.reu[pkey] = self.reu.get(pkey, 0) + 1
            if block.idle_since is not None:
                self._add_gap(pkey, now - block.idle_since)
        if was_idle and block.idle_since is not None:
            self._bump("hit_reuse_gap_s", gap_bucket(now - block.idle_since))
        self._bump("hit_depth", depth_bucket(block.depth))
        if block.session is None:
            self.c["hits_by_session_none"] += 1
        else:
            self.c["hits_with_session"] += 1

    def on_evicted(self, block, now):
        super().on_evicted(block, now)
        if block.id in self.demoted_ids:
            self.demoted_ids.discard(block.id)
            dh = self.demoted_hashes
            dh.pop(block.hash, 0)
            dh[block.hash] = None
            if len(dh) > DEMOTED_HASH_CAP:
                dh.popitem(last=False)
        if block.id in self.ext_ids:
            self.ext_ids.discard(block.id)
            eh = self.ext_hashes
            eh.pop(block.hash, 0)
            eh[block.hash] = None
            if len(eh) > DEMOTED_HASH_CAP:
                eh.popitem(last=False)
        if block.id in self.dead_ids:
            self.dead_ids.discard(block.id)
            xh = self.dead_hashes
            xh.pop(block.hash, 0)
            xh[block.hash] = None
            if len(xh) > DEMOTED_HASH_CAP:
                xh.popitem(last=False)
        pkey = self.binfo.pop(block.id, "")
        state = pkey.split("#")[0]
        if block.is_output:
            self.c["evict_output"] += 1
            return
        self.c["evict_prompt"] += 1
        tierN = state.startswith("N")
        if state:
            self._bump("evict_state", state)
            if not tierN:
                self._bump("evict_t1hit", state.split("|")[1])
                self._bump("evict_hits", hbucket(block.hits))
        age = None
        if block.idle_since is not None:
            age = gap_bucket(now - block.idle_since)
            self._bump("evict_age_tN" if tierN else "evict_age_t1", age)
        ghost = self.ghost
        ghost.pop(block.hash, None)
        ghost[block.hash] = (now, block.depth, block.hits, block.session is None, state, age, pkey, block.idle_since)
        if len(ghost) > GHOST_CAP:
            ghost.popitem(last=False)

    def stats(self):
        out = dict(self.c)
        out["sessions_seen"] = len(self.sess)
        out["ghost_size"] = len(self.ghost)
        out["refetched_size"] = len(self.refetched)
        for b in ("1", "2", "3-5", "6-20", "21+"):
            out["sess_nreq:" + b] = 0
        for s in self.sess.values():
            out["sess_nreq:" + nreq_bucket(s[NREQ])] += 1
        for st, v in self.visits.items():
            out["vis:" + st] = v
            out["ret:" + st] = self.returns.get(st, 0)
            out["p:" + st] = round(self._p_hat(st), 4)
        for st, v in self.ent.items():
            out["ent:" + st] = v
            out["reu:" + st] = self.reu.get(st, 0)
            out["pr:" + st] = round(self._p_reuse(st), 4)
            out["gap:" + st] = round(self._gap(st) / 1000.0, 1)
            out["bon:" + st] = round(self._bonus(st) / 1000.0, 1)
        ssum, scnt = {}, {}
        for pk, n in self.gcnt.items():
            st = pk.split("#")[0]
            ssum[st] = ssum.get(st, 0.0) + self.gsum[pk]
            scnt[st] = scnt.get(st, 0) + n
        for st, n in scnt.items():
            out["gap_state:" + st] = round(ssum[st] / n / 1000.0, 1)
            out["gap_state_n:" + st] = n
        for name, d in self.h.items():
            for b, v in d.items():
                out[name + ":" + b] = v
        return out
