"""Joint policy.

Eviction:
  1. generated-token blocks first (never reused);
  2. then prompt blocks by predicted next use: the time the block turned idle
     minus the gap its session usually leaves between the end of one turn and
     the arrival of the next (sessions not yet seen to return get PRIOR_MULT
     times the mean gap, so they go sooner);
  3. blocks of sessions with a request in the queue are kept back (parked);
     if nothing else is left, those of the sessions queued last go first.

Admission: first come first served, but the head of the queue is held back
when admitting it would leave less than GROWTH_BLOCKS of evictable or free
cache per running request: running out forces preemptions, which throw away
whole prompts.
"""
import heapq

from kvpolicy.api import Policy as Base

GROWTH_BLOCKS = 8        # cache kept in reserve per running request
PRIOR_MULT = 2.5        # predicted gap for sessions never seen to return, in mean gaps


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # insertion-ordered: oldest idle first
        self.heap = []       # (key, seq, id, stamp) of idle prompt blocks
        self.idle = {}       # id -> (stamp, session) of idle prompt blocks
        self.parked = {}     # session waiting in the queue -> its heap entries
        self.seq = 0
        self.n_cached = 0    # blocks in the cache
        self.sess_end = {}   # session -> when its last prompt block turned idle
        self.gap = {}        # session -> smoothed gap from turn end to next arrival
        self.gap_sum = 0.0
        self.gap_n = 0
        self.seen_req = set()
        self.waiting_sessions = set()
        self.wait_rank = {}
        self.n = {"held": 0, "fallback": 0, "preempted_seen": 0}

    # ---- cache ----
    def on_cached(self, block, now):
        self.n_cached += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        s = block.session
        self.sess_end[s] = now
        g = self.gap.get(s)
        if g is None:
            g = PRIOR_MULT * (self.gap_sum / self.gap_n if self.gap_n else 20000.0)
        self.seq += 1
        self.idle[block.id] = (block.stamp, s)
        heapq.heappush(self.heap, (now - g, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.n_cached -= 1
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        heap, idle, ws, parked = self.heap, self.idle, self.waiting_sessions, self.parked
        while heap and len(victims) < n:
            entry = heapq.heappop(heap)
            info = idle.get(entry[2])
            if info is None or info[0] != entry[3]:
                continue
            if info[1] in ws:
                parked.setdefault(info[1], []).append(entry)
                continue
            del idle[entry[2]]
            victims.append(entry[2])
        if len(victims) < n and parked:
            # sacrifice the sessions that will be admitted last, tails first
            rank = self.wait_rank
            for s in sorted(parked, key=lambda s: -rank.get(s, 0)):
                entries = parked[s]
                entries.sort()
                keep = []
                for entry in entries:
                    info = idle.get(entry[2])
                    if info is None or info[0] != entry[3]:
                        continue
                    if len(victims) < n:
                        del idle[entry[2]]
                        victims.append(entry[2])
                        self.n["fallback"] += 1
                    else:
                        keep.append(entry)
                parked[s] = keep
                if len(victims) >= n:
                    break
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        ws = {w.session for w in waiting}
        parked = self.parked
        for s in [s for s in parked if s not in ws]:
            for entry in parked.pop(s):
                heapq.heappush(self.heap, entry)
        self.waiting_sessions = ws
        self.wait_rank = {w.session: i for i, w in enumerate(waiting)}
        for w in waiting:
            if w.preempted:
                self.n["preempted_seen"] += 1
            if w.request in self.seen_req:
                continue
            self.seen_req.add(w.request)
            end = self.sess_end.get(w.session)
            if end is None:
                continue
            g = max(w.first_seen - end, 0.0)
            self.gap_sum += g
            self.gap_n += 1
            old = self.gap.get(w.session)
            self.gap[w.session] = g if old is None else 0.5 * old + 0.5 * g

        headroom = (self.capacity_blocks - self.n_cached
                    + len(self.idle) + len(self.idle_out))
        bs = self.block_size
        out = []
        for i, w in enumerate(waiting):
            need = -(-w.prompt_tokens // bs)
            if running and headroom - need < (running + 1) * GROWTH_BLOCKS:
                self.n["held"] += 1
                break
            headroom -= need
            running += 1
            out.append(i)
        return out

    def stats(self):
        d = dict(self.n)
        d["mean_gap_ms"] = self.gap_sum / self.gap_n if self.gap_n else None
        return d
