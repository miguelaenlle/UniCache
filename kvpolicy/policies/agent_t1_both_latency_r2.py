"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks
session by session, starting with the session predicted to return last
(from its own past think times), each session tail first.
Admission: smallest estimated uncached prompt first, with aging so long
prompts are not starved."""
import math
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}            # output blocks, insertion-ordered
        self.idle = {}                # prompt blocks, oldest idle first
        self.sess_idle = {}           # session -> {bid: None}, tail first
        self.bsess = {}               # idle prompt bid -> session
        self.sess_last = {}           # session -> last time one of its blocks turned idle
        # session -> {depth: count of cached prompt blocks at that depth}
        self.sess_depth = defaultdict(dict)
        self.blk = {}                 # id -> (session, depth) for cached prompt blocks
        self.first_depth = {}         # session -> shallowest prompt block it computed
        self.seen_req = set()
        self.waiting_sessions = set()
        self.req_t0 = {}              # request -> time its first block was cached
        self.req_sess = {}
        self.sess_dur = {}            # session -> EWMA of request run time (ms)
        self.glob_dur = 2000.0
        self.dur_w = 0.2              # tokens of prefill equivalent to 1 ms of run time
        self.dur_cap = 10000.0
        self.hit_age = []
        self.ev_age = []
        self.turns = defaultdict(int)  # session -> requests seen
        self.turn_w = 0.5
        self.window = 32          # candidates examined per victim
        self.durs = []
        self.dur_pairs = []
        self.log_gap = {}             # session -> EWMA of log think time (ms)
        self.glob_log_gap = math.log(15000.0)
        self.n_gaps = 0
        self.aging = 0.4           # tokens of uncached work forgiven per ms waited

    # ---- cache ----
    def on_cached(self, block, now):
        r = block.request
        if r not in self.req_t0:
            self.req_t0[r] = now
            self.req_sess[r] = block.session
        if block.is_output or block.session is None:
            return
        s = block.session
        fd = self.first_depth.get(s)
        if fd is None or block.depth < fd:
            self.first_depth[s] = block.depth
        d = self.sess_depth[s]
        d[block.depth] = d.get(block.depth, 0) + 1
        self.blk[block.id] = (s, block.depth)

    def on_idle(self, block, now):
        r = block.request
        t0 = self.req_t0.pop(r, None)
        if t0 is not None:
            # first block of r to turn idle: r just ended
            s = self.req_sess.pop(r)
            dur = now - t0
            self.durs.append(dur)
            old = self.sess_dur.get(s)
            if old is not None:
                self.dur_pairs.append((old, dur))
            self.sess_dur[s] = dur if old is None else 0.5 * old + 0.5 * dur
            self.glob_dur += (dur - self.glob_dur) * 0.01
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = block.session
        q = self.sess_idle.get(s)
        if q is None:
            q = self.sess_idle[s] = {}
        q[block.id] = None
        self.idle[block.id] = now
        self.bsess[block.id] = s
        self.sess_last[s] = now

    def _drop(self, bid):
        if self.idle_out.pop(bid, 0) is None:
            return
        self.idle.pop(bid, None)
        s = self.bsess.pop(bid, None)
        if s is not None:
            q = self.sess_idle[s]
            q.pop(bid, None)
            if not q:
                del self.sess_idle[s]

    def on_hit(self, block, now, was_idle):
        if was_idle and not block.is_output:
            t = self.idle.get(block.id)
            if t is not None:
                self.hit_age.append(now - t)
        self._drop(block.id)

    def on_evicted(self, block, now):
        if not block.is_output:
            t = self.idle.get(block.id)
            if t is not None:
                self.ev_age.append(now - t)
        self._drop(block.id)
        info = self.blk.pop(block.id, None)
        if info is not None:
            d = self.sess_depth.get(info[0])
            if d is not None:
                c = d.get(info[1], 0) - 1
                if c <= 0:
                    d.pop(info[1], None)
                    if not d:
                        del self.sess_depth[info[0]]
                else:
                    d[info[1]] = c

    def _remaining(self, s, e):
        """Predicted ms until session s, idle for e ms, sends its next request."""
        return e / (1.0 + self.turn_w * math.log(1 + self.turns.get(s, 0)))

    def select_victims(self, n, now):
        out = []
        for bid in self.idle_out:
            if len(out) >= n:
                return out
            out.append(bid)
        need = n - len(out)
        # blocks of sessions with a request in the queue are about to be reused:
        # evict them only when nothing else is left
        wait, bsess, later = self.waiting_sessions, self.bsess, []
        # among the oldest idle blocks, evict those predicted to return last;
        # the stable sort keeps a session's blocks tail first
        window = need * self.window
        cand = []
        rem = {}
        for bid, t in self.idle.items():
            if len(cand) >= window:
                break
            s = bsess.get(bid)
            if s in wait:
                later.append(bid)
                continue
            r = rem.get((s, t))
            if r is None:
                r = rem[(s, t)] = self._remaining(s, now - t)
            cand.append((-r, len(cand), bid))
        cand.sort()
        for _, _, bid in cand[:need]:
            out.append(bid)
        if len(out) >= n:
            return out
        for bid in later:
            if len(out) >= n:
                break
            out.append(bid)
        return out

    # ---- queue ----
    def cached_tokens(self, w):
        d = self.sess_depth.get(w.session)
        if not d:
            return 0
        # depths below the session's own first block are a shared prefix
        # computed by another session; assume it is still cached (it is hot)
        k = self.first_depth.get(w.session, 0)
        while k in d:
            k += 1
        return min(w.prompt_tokens, k * self.block_size)

    def _arrived(self, w, now):
        s = w.session
        last = self.sess_last.get(s)
        if last is None or now <= last:
            return
        lg = math.log(now - last)
        old = self.log_gap.get(s)
        self.log_gap[s] = lg if old is None else 0.5 * old + 0.5 * lg
        self.n_gaps += 1
        self.glob_log_gap += (lg - self.glob_log_gap) * 0.01

    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting}
        for w in waiting:
            if w.request not in self.seen_req:
                self.seen_req.add(w.request)
                self.turns[w.session] += 1
                self._arrived(w, now)
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-1e18, i))
                continue
            work = (w.prompt_tokens - self.cached_tokens(w)
                    + self.dur_w * min(self.dur_cap, self.sess_dur.get(w.session, self.glob_dur)))
            age = now - w.first_seen
            keys.append((work - age * self.aging, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        xs = sorted(self.durs)
        q = [round(xs[int(p * (len(xs) - 1))]) for p in (0, .1, .25, .5, .75, .9, .99, 1)] if xs else None
        ps = self.dur_pairs
        corr = None
        if len(ps) > 2:
            import statistics as st
            a = [math.log(1 + p[0]) for p in ps]
            b = [math.log(1 + p[1]) for p in ps]
            corr = st.correlation(a, b)
        def qq(v):
            v = sorted(v)
            return [round(v[int(p * (len(v) - 1))]) for p in (0, .1, .25, .5, .75, .9, .99, 1)] if v else None
        return {"hit_age": qq(self.hit_age), "n_hit": len(self.hit_age),
                "ev_age": qq(self.ev_age), "n_ev": len(self.ev_age), "dur_q": q,"dur_corr_log": corr, "glob_dur": round(self.glob_dur),"glob_gap_ms": round(math.exp(self.glob_log_gap)), "n_gaps": self.n_gaps,
                "idle_sessions": len(self.sess_idle)}
