"""Session-aware joint policy.

Queue: requests from sessions already seen (a follow-up turn, so the session is
multi-turn and counts toward the score) go first; within a class, shorter prompts
first, with an ageing guard so nothing starves.
Cache: generated-token blocks go first, then prompt blocks of sessions that have
only ever sent one request, then the rest; LRU within each class."""
import heapq

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of the live heap entry
        self.seq = 0
        self.seen = {}           # session -> number of requests shown
        self.req_seen = set()
        self.calls = 0
        self.followups = 0
        self.held = {}           # session -> prompt blocks of it in cache
        self.W_CLASS = 1e9
        self.W_LEN = 50.0
        self.CAP_NEW = 24        # new sessions are admitted only below this many running
        self.BONUS = 300000.0    # ms of extra life for a multi-turn session's blocks
        self.last_idle = {}
        self.t1_by_s = {}
        self.r_first = {}   # request -> (first seen, turn, session, prompt)
        self.r_start = {}   # request -> first cache activity
        self.r_end = {}     # request -> last idle
        self.gap2, self.gapn, self.t2_held, self.t1_len, self.t2_len = [], [], [], [], []

    # ---- cache ----
    def _cls(self, block):
        if block.is_output:
            return 0
        s = block.session
        if s is None:
            return 1
        n = self.seen.get(s, 0)
        if n >= 2:
            return 3
        return 2

    def on_cached(self, block, now):
        if block.request not in self.r_start:
            self.r_start[block.request] = now
        if not block.is_output and block.session is not None:
            self.held[block.session] = self.held.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.session is not None:
            self.last_idle[block.session] = now
        if block.request not in self.r_end:
            self.r_end[block.request] = now
        c = self._cls(block)
        k = now - 1e12 if c == 0 else now + self.BONUS * (c - 2)
        heapq.heappush(self.heap, (k, -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.session is not None:
            self.held[block.session] -= 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.calls += 1
        seen, req_seen = self.seen, self.req_seen
        keys = []
        for i, w in enumerate(waiting):
            if w.request not in req_seen:
                req_seen.add(w.request)
                if w.session is not None:
                    c = seen.get(w.session, 0) + 1
                    seen[w.session] = c
                    if c >= 2:
                        self.followups += 1
                        li = self.last_idle.get(w.session)
                        if li is not None:
                            (self.gap2 if c == 2 else self.gapn).append(now - li)
                        if c == 2:
                            self.t2_held.append(16 * self.held.get(w.session, 0) / w.prompt_tokens)
                            self.t2_len.append(w.prompt_tokens)
                    else:
                        self.t1_by_s[w.session] = w.prompt_tokens
            if w.request not in self.r_first:
                self.r_first[w.request] = (now, seen.get(w.session, 0), w.session, w.prompt_tokens)
            follow = w.session is not None and seen.get(w.session, 0) >= 2
            age = now - w.first_seen
            if w.preempted:
                pri = -1e12
            else:
                todo = w.prompt_tokens - 16 * self.held.get(w.session, 0)
                if todo < 0:
                    todo = 0
                pri = (0 if follow else self.W_CLASS) + todo * self.W_LEN - age
            keys.append((pri, i))
        keys.sort()
        out = []
        slots = running
        for pri, i in keys:
            if pri >= self.W_CLASS * 0.5 and slots >= self.CAP_NEW:
                break
            out.append(i)
            slots += 1
        return out

    def _hist(self, xs):
        edges = [64, 128, 256, 512, 1024, 2048, 4096, 8192, 1e9]
        h = [0] * len(edges)
        for x in xs:
            for j, e in enumerate(edges):
                if x < e:
                    h[j] += 1
                    break
        return h

    def stats(self):
        def q(xs):
            if not xs:
                return None
            xs = sorted(xs)
            return [round(xs[int(f * (len(xs) - 1))], 2) for f in (0, .1, .25, .5, .75, .9, 1)]
        agg = {}
        for r, (t0, turn, s, p) in self.r_first.items():
            if self.seen.get(s, 0) < 2 or r not in self.r_end:
                continue
            b = "t1" if turn == 1 else ("t2-5" if turn <= 5 else ("t6-20" if turn <= 20 else "t21+"))
            a = agg.setdefault(b, [0, 0.0, 0.0, 0.0])
            a[0] += 1
            a[1] += self.r_start.get(r, t0) - t0
            a[2] += self.r_end[r] - t0
            a[3] += p
        lat = {b: [a[0], round(a[1] / a[0]), round(a[2] / a[0]), round(a[3] / a[0])] for b, a in agg.items()}
        turns = {}
        for c in self.seen.values():
            turns[c] = turns.get(c, 0) + 1
        return {"lat_multi[n,wait,end,prompt]": lat, "calls": self.calls,"followups": self.followups,
                "sessions": len(self.seen), "requests": len(self.req_seen),
                "gap2": q(self.gap2), "gapn": q(self.gapn), "t2_held": q(self.t2_held),
                "t1_multi": q([v for s, v in self.t1_by_s.items() if self.seen[s] > 1]),
                "t1_single": q([v for s, v in self.t1_by_s.items() if self.seen[s] == 1]),
                "t1_hist_multi": self._hist([v for s, v in self.t1_by_s.items() if self.seen[s] > 1]),
                "t1_hist_single": self._hist([v for s, v in self.t1_by_s.items() if self.seen[s] == 1]),
"t2_len": q(self.t2_len),
                "turns": sorted(turns.items())}
