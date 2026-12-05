"""Session-aware joint policy.

Eviction, in order:
  1. generated-token blocks (never reused);
  2. prompt blocks of sessions not believed multi-turn, least recently used;
  3. blocks of multi-turn sessions believed finished (idle a long time);
  4. blocks of live multi-turn sessions, least recently active session first,
     sessions with a request waiting in the queue last.
A session is believed multi-turn once it sends a second request, or when its
first prompt is long (in this traffic long first prompts open conversations).

Admission: follow-up turns first (prefix cached, and they are what the score
measures), then short first turns, then long first turns. A new conversation
is held back while too many are active, so the active ones stay cached.
"""
from itertools import islice

from kvpolicy.api import Policy as Base

LONG_FIRST = 4096      # a first prompt this long usually opens a multi-turn session
ACTIVE_WINDOW = 15000.0  # ms since its last answer for a session to count as live
MAX_ACTIVE = 1000      # live conversations before new ones are held back
WS_FRAC = 100.0        # live conversations' prompt blocks, as a share of the cache
EVICT_QUIET = 2000.0   # ms without evicting a live session before admitting a new one


class Sess:
    __slots__ = ("idle", "last_end", "last_req", "last_arr", "n", "multi", "waiting", "blocks")

    def __init__(self):
        self.blocks = 0       # prompt blocks of its latest request
        self.idle = {}        # block id -> None, oldest idle first
        self.last_end = -1e18
        self.last_req = None
        self.last_arr = -1e18
        self.n = 0
        self.multi = False
        self.waiting = None   # queue position at last order(), or None


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.max_active = params.get("max_active", MAX_ACTIVE)
        self.out_idle = {}
        self.cold_idle = {}
        self.sess = {}
        self.where = {}
        self.req_seen = set()
        self.held = 0
        self.max_live = 0
        self.ws_frac = params.get("ws_frac", WS_FRAC)
        self.evict_quiet = params.get("evict_quiet", EVICT_QUIET)
        self.last_live_evict = -1e18
        self.live_evicts = 0
        self.ws_sum = 0
        self.ws_n = 0

    def _s(self, session):
        s = self.sess.get(session)
        if s is None:
            s = self.sess[session] = Sess()
        return s

    def _live(self, s, now):
        return s.last_arr > s.last_end or now - s.last_end < ACTIVE_WINDOW

    # ---- cache ----
    def on_idle(self, block, now):
        bid = block.id
        if block.is_output or block.session is None:
            (self.out_idle if block.is_output else self.cold_idle)[bid] = None
            self.where[bid] = None
            return
        s = self._s(block.session)
        if block.request == s.last_req:
            s.last_end = now
        if s.multi:
            s.idle[bid] = None
            self.where[bid] = block.session
        else:
            self.cold_idle[bid] = None
            self.where[bid] = None

    def _drop(self, bid):
        sk = self.where.pop(bid, 0)
        if sk is None:
            self.out_idle.pop(bid, None)
            self.cold_idle.pop(bid, None)
        elif sk != 0:
            self.sess[sk].idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims = list(islice(self.out_idle, n))
        if len(victims) < n:
            victims.extend(islice(self.cold_idle, n - len(victims)))
        if len(victims) < n:
            cands = []
            for sk, s in self.sess.items():
                if s.idle:
                    if s.waiting is not None:
                        k = (2, -s.waiting)
                    elif self._live(s, now):
                        k = (1, max(s.last_end, s.last_arr))
                    else:
                        k = (0, s.last_end)
                    cands.append((k, sk))
            cands.sort()
            for k, sk in cands:
                need = n - len(victims)
                if need <= 0:
                    break
                if k[0] > 0:
                    self.last_live_evict = now
                    self.live_evicts += 1
                victims.extend(islice(self.sess[sk].idle, need))
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        for s in self.sess.values():
            s.waiting = None
        keys = []
        new_conv = []
        for i, w in enumerate(waiting):
            sk = w.session
            cls = 1
            if sk is not None:
                s = self._s(sk)
                if w.request not in self.req_seen:
                    self.req_seen.add(w.request)
                    s.n += 1
                    s.last_req = w.request
                    s.last_arr = w.first_seen
                    s.blocks = w.prompt_tokens // self.block_size + 1
                    if s.n > 1 or w.prompt_tokens >= LONG_FIRST:
                        s.multi = True
                if s.n > 1:
                    cls = 0
                elif s.multi:
                    cls = 2
            if w.preempted:
                cls = 0
            if cls == 2:
                new_conv.append((w.first_seen, i, sk))
            elif cls == 0 and sk is not None:
                # shortest uncached prompt first
                s = self.sess[sk]
                keys.append((0, max(0, s.blocks - len(s.idle)), i, sk))
            else:
                keys.append((cls, w.first_seen, i, sk))
        keys.sort()
        live = 0
        ws = 0
        for s in self.sess.values():
            if s.multi and s.n > 1 and self._live(s, now):
                live += 1
                ws += s.blocks
        self.max_live = max(self.max_live, live)
        self.ws_sum += ws
        self.ws_n += 1
        budget = self.ws_frac * self.capacity_blocks
        new_conv.sort()
        thrashing = now - self.last_live_evict < self.evict_quiet
        for t, i, sk in new_conv:
            nb = self.sess[sk].blocks
            if not thrashing and live < self.max_active and ws + nb <= budget:
                keys.append((2, t, i, sk))
                live += 1
                ws += nb
            else:
                self.held += 1
        out = []
        for pos, k in enumerate(keys):
            out.append(k[2])
            if k[3] is not None:
                self.sess[k[3]].waiting = pos
        return out

    def stats(self):
        return {"multi": sum(1 for s in self.sess.values() if s.multi),
                "held": self.held, "live_evicts": self.live_evicts,"max_live": self.max_live,
                "ws_mean_frac": self.ws_sum / max(1, self.ws_n) / self.capacity_blocks}
