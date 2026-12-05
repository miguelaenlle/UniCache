"""Evict idle generated-token blocks first, then prompt blocks of short (under
CHEAP_BLOCKS) latest requests (under 32 blocks before 32-63), then prompt blocks of "doomed" sessions, then the
remaining prompt blocks least recently used. A short prompt meets the TTFT
target even when it misses, so its blocks are the cheapest prompt blocks to lose;
the shared-prefix guard below applies to them too.

Generated text never reappears in a follow-up prompt, so output blocks are
never reused (they leave oldest-idle first). A session is doomed when its last
two idle-to-return gaps both exceeded doom_ms: LRU would evict its blocks before
it returns anyway, so they leave as soon as they are needed, in the order they
went idle (tail first). That lengthens the LRU horizon for everyone else. A
block is doomed only if its hits do not exceed the session's own later requests,
so prefixes shared with other sessions stay in LRU order. doom_ms tracks
DOOM_FRAC times the LRU horizon (an EWMA of the idle age of evicted non-doomed
prompt blocks), clamped to [DOOM_MIN_MS, DOOM_MAX_MS].
"""
from collections import OrderedDict
from itertools import islice

from kvpolicy.api import Policy as Base

DOOM_MS = 20_000  # initial threshold
DOOM_FRAC = 0.7
DOOM_MIN_MS = 15_000
DOOM_MAX_MS = 60_000
HORIZON_ALPHA = 1e-4
HORIZON_INIT_MS = 25_000.0
CHEAP_BLOCKS = 64  # latest request shorter than this (1024 tokens) is cheap to miss
CB_NAMES = ("<32", "32-63")  # cheap length bands, by L+1; band 1 leaves before band 2
DOOM_WARMUP = 50_000  # prompt evictions before doom_ms min/max are recorded
REGRET_WINDOW = 200_000
MAX_SESSIONS = 8192  # per-session state kept for the most recently active sessions
MAX_REQS = 32768     # req_turn entries kept, oldest dropped first
IDLE_EDGES = (10_000, 60_000, 300_000)  # ms
IDLE_NAMES = ("<10s", "10-60s", "60-300s", ">300s")
HIT_NAMES = ("0", "1", "2-9", "10+")
RET_EDGES = (1_000, 3_000, 10_000, 30_000, 100_000)  # ms
RET_NAMES = ("<1s", "1-3s", "3-10s", "10-30s", "30-100s", ">100s")
RC_EDGES = (9, 33, 129)  # blocks
RC_NAMES = ("1-8", "9-32", "33-128", "129+")
RC_KEEP = 64  # open requests tracked for recompute_per_request
DG_EDGES = (10_000, 20_000, 30_000)  # ms
DG_NAMES = ("<10s", "10-20s", "20-30s", ">30s")
DP_EDGES = (10_000, 20_000, 30_000, 45_000, 60_000)  # ms, min of the last two gaps
DP_NAMES = ("<10s", "10-20s", "20-30s", "30-45s", "45-60s", ">60s")
DL_EDGES = (32, 128, 256)  # blocks
DL_NAMES = ("<32", "32-128", "128-256", "256+")
DM_EDGES = (15_000, 18_000, 20_000, 25_000, 30_000, 45_000)  # ms
DM_NAMES = ("<15s", "15-18s", "18-20s", "20-25s", "25-30s", "30-45s", "45s+")
HZ_EDGES = (15_000, 20_000, 30_000, 60_000, 120_000)  # ms, raw horizon
HZ_NAMES = ("<15s", "15-20s", "20-30s", "30-60s", "60-120s", "120s+")


def _bucket(x, edges):
    for i, e in enumerate(edges):
        if x < e:
            return i
    return len(edges)


def _hit_bucket(h):
    return 0 if h == 0 else 1 if h == 1 else 2 if h < 10 else 3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}     # insertion-ordered: oldest idle first
        self.idle_cheap1 = {}  # insertion-ordered: prompt blocks of <32-block latest requests -> band 1
        self.idle_cheap2 = {}  # insertion-ordered: prompt blocks of 32-63-block latest requests -> band 2
        self.idle_doomed = {}  # insertion-ordered: prompt blocks of doomed sessions
        self.idle = {}         # insertion-ordered: other idle prompt blocks, oldest first
        self.gaps = {}         # session -> (latest gap, previous gap or None), ms
        self.nreq = {}         # session -> requests seen
        self.req_turn = OrderedDict()  # request -> its session's request count when it appeared
        self.sess_lru = OrderedDict()  # session -> None, least recently active first
        self.prev_req = {}     # session -> the request before its latest one
        self.last_none_req = None
        self.n_requests = 0
        self.n_sessions = 0
        self.session_cap_evictions = 0
        self.doom_ms = float(DOOM_MS)
        self.horizon = HORIZON_INIT_MS  # EWMA idle age of evicted non-doomed prompt blocks

        # measurement
        self.evicted_output = 0
        self.evicted_prompt = 0
        self.evicted_prompt_idle_ms = 0.0
        self.nondoomed_idle_ms = 0.0
        self.evicted_hashes = OrderedDict()  # hash -> (hit, idle, from doomed tier, cheap band or 0)
        self.recached_prompt = 0
        self.regret_by_hits = [0] * 4
        self.regret_by_idle = [0] * 4
        self.doomed_idle_blocks = 0
        self.doomed_evicted = 0
        self.doomed_regret = 0
        self.doomed_shared_kept = 0
        self.cheap_idle_blocks = 0
        self.cheap_evicted = 0
        self.cheap_regret = 0
        self.cheap_shared_kept = 0
        self.cheap_idle_by_len = [0, 0]
        self.cheap_regret_by_len = [0, 0]
        self.cheap_evicted_by_len = [0, 0]
        self.sess_doomed = {}  # session -> doomed at its last idle
        self.doomed_gap = [0] * 4
        self.doom_precision = [[0] * 4 for _ in DP_NAMES]
        self.blocks_cached = 0
        self.blocks_session_none = 0
        self.sess_last_idle = {}  # session -> last time its latest request's prompt block went idle
        self.ret = [0] * 6
        self.sess_prev_ret = {}  # session -> previous idle-to-return bucket
        self.ret_repeat_n = 0
        self.ret_repeat_match = 0
        self.rc_open = OrderedDict()  # request -> recomputed blocks, oldest first
        self.rc_sess = {}  # session -> its latest request
        self.rc_hist = [0] * 4
        self.req_maxd = {}  # session's latest request -> its max computed prompt depth
        self.doomed_req_len = [0] * 4
        self.len_counted = {}  # session -> its request already counted in doomed_req_len
        self.doom_ms_min = None
        self.doom_ms_max = None
        self.doom_ms_hist = [0] * len(DM_NAMES)
        self.horizon_hist = [0] * 6
        self.doom_at_floor = 0
        self.doom_at_ceiling = 0
        self.doom_ms_sum = 0.0
        self.doom_ms_n = 0

    def _rc_flush(self, r):
        c = self.rc_open.pop(r, 0)
        if c:
            self.rc_hist[_bucket(c, RC_EDGES)] += 1

    def _drop_session(self, s):
        self.session_cap_evictions += 1
        self.nreq.pop(s, None)
        self.gaps.pop(s, None)
        self.sess_last_idle.pop(s, None)
        self.sess_doomed.pop(s, None)
        self.sess_prev_ret.pop(s, None)
        self.len_counted.pop(s, None)
        self.prev_req.pop(s, None)
        r = self.rc_sess.pop(s, None)
        if r is not None:
            self.req_maxd.pop(r, None)

    def on_cached(self, block, now):
        self.blocks_cached += 1
        s = block.session
        if s is None:
            self.blocks_session_none += 1
        r = block.request
        if s is None:
            if r != self.last_none_req:
                self.last_none_req = r
                self.n_requests += 1
        elif r != self.rc_sess.get(s) and r != self.prev_req.get(s):
            # a late block of the previous request is not a new request
            self.n_requests += 1
            sl = self.sess_lru
            sl[s] = None
            sl.move_to_end(s)
            if len(sl) > MAX_SESSIONS:
                self._drop_session(sl.popitem(last=False)[0])
            n = self.nreq.get(s, 0) + 1
            if n == 1:
                self.n_sessions += 1
            self.nreq[s] = n
            rt = self.req_turn
            rt[r] = n
            if len(rt) > MAX_REQS:
                rt.popitem(last=False)
            li = self.sess_last_idle.get(s)
            if li is not None:
                g = now - li
                b = _bucket(g, RET_EDGES)
                self.ret[b] += 1
                pb = self.sess_prev_ret.get(s)
                if pb is not None:
                    self.ret_repeat_n += 1
                    if abs(pb - b) <= 1:
                        self.ret_repeat_match += 1
                self.sess_prev_ret[s] = b
                old = self.gaps.get(s)
                if old is not None and old[1] is not None:
                    self.doom_precision[_bucket(min(old), DP_EDGES)][_bucket(g, DG_EDGES)] += 1
                self.gaps[s] = (g, old[0] if old is not None else None)
                if self.sess_doomed.pop(s, False):
                    self.doomed_gap[_bucket(g, DG_EDGES)] += 1
            prev = self.rc_sess.get(s)
            if prev is not None:
                self._rc_flush(prev)
                self.req_maxd.pop(prev, None)
            self.prev_req[s] = prev
            self.rc_sess[s] = r
        if not block.is_output:
            if s is not None and self.rc_sess.get(s) == r:
                md = self.req_maxd
                if block.depth > md.get(r, -1):
                    md[r] = block.depth
            info = self.evicted_hashes.pop(block.hash, None)
            if info is not None:
                self.recached_prompt += 1
                self.regret_by_hits[info[0]] += 1
                self.regret_by_idle[info[1]] += 1
                if info[2]:
                    self.doomed_regret += 1
                if info[3]:
                    self.cheap_regret += 1
                    self.cheap_regret_by_len[info[3] - 1] += 1
                rc = self.rc_open
                if r in rc:
                    rc[r] += 1
                else:
                    rc[r] = 1
                    if len(rc) > RC_KEEP:
                        self._rc_flush(next(iter(rc)))

    def on_idle(self, block, now):
        self.idle_cheap1.pop(block.id, None)
        self.idle_cheap2.pop(block.id, None)
        self.idle_doomed.pop(block.id, None)
        self.idle.pop(block.id, None)
        if block.is_output:
            self.idle_out[block.id] = None
            return
        dm = self.doom_ms
        self.doom_ms_sum += dm
        self.doom_ms_n += 1
        self.doom_ms_hist[_bucket(dm, DM_EDGES)] += 1
        self.horizon_hist[_bucket(self.horizon, HZ_EDGES)] += 1
        if dm == DOOM_MIN_MS:
            self.doom_at_floor += 1
        elif dm == DOOM_MAX_MS:
            self.doom_at_ceiling += 1
        s = block.session
        doomed = False
        if s is not None:
            own = block.request == self.rc_sess.get(s)
            gp = self.gaps.get(s)
            doomed = gp is not None and gp[1] is not None and min(gp) > dm
            if own:
                self.sess_last_idle[s] = now
                self.sess_doomed[s] = doomed
                L = self.req_maxd.get(block.request)
                if L is not None and L + 1 < CHEAP_BLOCKS:
                    n = self.nreq.get(s, 0)
                    own_reuses = n - self.req_turn.get(block.request, n)
                    if block.hits > own_reuses:
                        self.cheap_shared_kept += 1
                    else:
                        # a short prompt passes TTFT even when it misses
                        self.cheap_idle_blocks += 1
                        if L + 1 < 32:
                            self.cheap_idle_by_len[0] += 1
                            self.idle_cheap1[block.id] = 1
                        else:
                            self.cheap_idle_by_len[1] += 1
                            self.idle_cheap2[block.id] = 2
                        return
            if doomed:
                # each later request of s hits this block at most once; any
                # extra hit came from another session, so keep it in LRU
                n = self.nreq.get(s, 0)
                own_reuses = n - self.req_turn.get(block.request, n)
                if block.hits > own_reuses:
                    doomed = False
                    self.doomed_shared_kept += 1
        if doomed:
            self.doomed_idle_blocks += 1
            r = block.request
            if r == self.rc_sess.get(s) and self.len_counted.get(s) != r:
                # first doomed block of the latest request is its tail: count it once
                self.len_counted[s] = r
                d = self.req_maxd.get(r, 0)
                self.doomed_req_len[_bucket(d + 1, DL_EDGES)] += 1
            self.idle_doomed[block.id] = None
            return
        self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle_cheap1.pop(block.id, None)
        self.idle_cheap2.pop(block.id, None)
        self.idle_doomed.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        cheap_band = self.idle_cheap1.pop(block.id, 0) or self.idle_cheap2.pop(block.id, 0)
        from_cheap = cheap_band != 0
        from_doomed = block.id in self.idle_doomed
        self.idle_doomed.pop(block.id, None)
        self.idle.pop(block.id, None)
        if block.is_output:
            self.evicted_output += 1
            return
        self.evicted_prompt += 1
        if from_doomed:
            self.doomed_evicted += 1
        if from_cheap:
            self.cheap_evicted += 1
            self.cheap_evicted_by_len[cheap_band - 1] += 1
        age = now - block.idle_since if block.idle_since is not None else 0.0
        self.evicted_prompt_idle_ms += age
        if not from_doomed and not from_cheap:
            self.nondoomed_idle_ms += age
            if block.idle_since is not None:
                self.horizon += HORIZON_ALPHA * (age - self.horizon)
                dm = min(DOOM_MAX_MS, max(DOOM_MIN_MS, DOOM_FRAC * self.horizon))
                self.doom_ms = dm
                if self.evicted_prompt > DOOM_WARMUP:
                    if self.doom_ms_min is None or dm < self.doom_ms_min:
                        self.doom_ms_min = dm
                    if self.doom_ms_max is None or dm > self.doom_ms_max:
                        self.doom_ms_max = dm
        eh = self.evicted_hashes
        eh[block.hash] = (_hit_bucket(block.hits), _bucket(age, IDLE_EDGES), from_doomed, cheap_band)
        eh.move_to_end(block.hash)
        if len(eh) > REGRET_WINDOW:
            eh.popitem(last=False)

    def select_victims(self, n, now):
        victims = list(islice(self.idle_out, n))
        if len(victims) < n:
            victims.extend(islice(self.idle_cheap1, n - len(victims)))
        if len(victims) < n:
            victims.extend(islice(self.idle_cheap2, n - len(victims)))
        if len(victims) < n:
            victims.extend(islice(self.idle_doomed, n - len(victims)))
        if len(victims) < n:
            victims.extend(islice(self.idle, n - len(victims)))
        return victims

    def stats(self):
        ep = self.evicted_prompt
        rc_hist = list(self.rc_hist)
        for c in self.rc_open.values():
            rc_hist[_bucket(c, RC_EDGES)] += 1
        return {
            "doom_ms_initial": DOOM_MS,
            "doom_ms_final": self.doom_ms,
            "horizon_final": self.horizon,
            "doom_ms_min_after_warmup": self.doom_ms_min,
            "doom_ms_max_after_warmup": self.doom_ms_max,
            "evicted_output": self.evicted_output,
            "evicted_prompt": ep,
            "recached_prompt": self.recached_prompt,
            "doomed_idle_blocks": self.doomed_idle_blocks,
            "doomed_evicted": self.doomed_evicted,
            "doomed_regret": self.doomed_regret,
            "doomed_shared_kept": self.doomed_shared_kept,
            "cheap_blocks": CHEAP_BLOCKS,
            "cheap_idle_blocks": self.cheap_idle_blocks,
            "cheap_evicted": self.cheap_evicted,
            "cheap_regret": self.cheap_regret,
            "cheap_shared_kept": self.cheap_shared_kept,
            "cheap_idle_by_len": dict(zip(CB_NAMES, self.cheap_idle_by_len)),
            "cheap_regret_by_len": dict(zip(CB_NAMES, self.cheap_regret_by_len)),
            "cheap_evicted_by_len": dict(zip(CB_NAMES, self.cheap_evicted_by_len)),
            "doom_ms_hist": dict(zip(DM_NAMES, self.doom_ms_hist)),
            "horizon_hist": dict(zip(HZ_NAMES, self.horizon_hist)),
            "doom_at_floor": self.doom_at_floor,
            "doom_at_ceiling": self.doom_at_ceiling,
            "doom_ms_mean": self.doom_ms_sum / self.doom_ms_n if self.doom_ms_n else 0.0,
            "doomed_evicted_frac": self.doomed_evicted / ep if ep else 0.0,
            "doomed_req_len": dict(zip(DL_NAMES, self.doomed_req_len)),
            "doomed_return_gap": dict(zip(DG_NAMES, self.doomed_gap)),
            "doom_precision": {
                rn: dict(zip(DG_NAMES, row)) for rn, row in zip(DP_NAMES, self.doom_precision)
            },
            "regret_by_hits": dict(zip(HIT_NAMES, self.regret_by_hits)),
            "regret_by_idle_age": dict(zip(IDLE_NAMES, self.regret_by_idle)),
            "idle_to_return": dict(zip(RET_NAMES, self.ret)),
            "idle_to_return_repeat": {
                "pairs": self.ret_repeat_n,
                "within_one_bucket_frac": (
                    self.ret_repeat_match / self.ret_repeat_n if self.ret_repeat_n else 0.0
                ),
            },
            "recompute_per_request": dict(zip(RC_NAMES, rc_hist)),
            "sessions_seen": self.n_sessions,
            "requests_seen": self.n_requests,
            "sessions_tracked": len(self.sess_lru),
            "req_turn_size": len(self.req_turn),
            "session_cap_evictions": self.session_cap_evictions,
            "blocks_session_none_frac": (
                self.blocks_session_none / self.blocks_cached if self.blocks_cached else 0.0
            ),
            "evicted_prompt_mean_idle_ms": self.evicted_prompt_idle_ms / ep if ep else 0.0,
            "evicted_nondoomed_prompt_mean_idle_ms": (
                self.nondoomed_idle_ms / (ep - self.doomed_evicted - self.cheap_evicted)
                if ep > self.doomed_evicted + self.cheap_evicted else 0.0
            ),
        }
