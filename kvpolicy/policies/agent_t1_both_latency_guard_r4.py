"""Joint policy: output-first, session-biased LRU eviction that spares queued
sessions, plus cost-aware admission.

Eviction: blocks holding generated tokens go first (never reused), then prompt
blocks least recently used, shifted by how soon the block's session is expected
back (from its own gaps between turns). Blocks of sessions with a request
waiting in the queue are skipped while anything else is evictable.
Admission: least estimated uncached prompt work first, with ageing."""
import heapq

from kvpolicy.api import Policy as Base

AGE_TOKENS_PER_MS = 2.0
HOLD_RUNNING = 18 # with at least this many running...
HOLD_WORK = 64   # ...hold back requests with more uncached work than this
HOLD_MAX_WAIT = 6000.0  # ms; never hold a request longer than this
DEFAULT_GAP = 13000.0   # ms
GAP_WEIGHT = 0.0
GAP_CAP = 20000.0
FIRST_SHIFT = 0.0     # extra shift for sessions never seen to come back
EWMA = 0.3


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}        # id -> stamp of live heap entry
        self.seq = 0
        self.waiting_sessions = set()
        self.depths = {}      # session -> set of cached prompt-block depths
        self.prefix = {}      # session -> contiguous cached blocks from depth 0
        self.last_idle = {}
        self.last_arrival = {}
        self.gap = {}         # session -> EWMA gap between turns (ms)
        self.err = [0.0, 0.0, 0]
        self.protected = 0
        self.held = 0

    # ---- cache ----
    def _arrive(self, s, now):
        li = self.last_idle.get(s)
        if li is None:
            return
        la = self.last_arrival.get(s)
        if la is None or la < li:
            self.last_arrival[s] = now
            g = now - li
            old = self.gap.get(s)
            if old is None:
                self.gap[s] = g
            else:
                e = self.err
                e[0] += abs(g - old)
                e[1] += abs(g - DEFAULT_GAP)
                e[2] += 1
                self.gap[s] = old + EWMA * (g - old)

    def on_cached(self, block, now):
        s = block.session
        if s is None or block.is_output:
            return
        self._arrive(s, now)
        d = self.depths.get(s)
        if d is None:
            d = self.depths[s] = set()
            self.prefix[s] = 0
        d.add(block.depth)
        p = self.prefix[s]
        if block.depth == p:
            while p in d:
                p += 1
            self.prefix[s] = p

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        s = block.session
        if block.is_output:
            k = -1e18
        else:
            k = now
            if s is not None:
                self.last_idle[s] = now
                g = self.gap.get(s)
                if g is None:
                    k -= FIRST_SHIFT
                else:
                    sh = GAP_WEIGHT * (DEFAULT_GAP - g)
                    if sh > GAP_CAP:
                        sh = GAP_CAP
                    elif sh < -GAP_CAP:
                        sh = -GAP_CAP
                    k += sh
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp, s))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if block.session is not None and not block.is_output:
            self._arrive(block.session, now)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        s = block.session
        if s is None or block.is_output:
            return
        d = self.depths.get(s)
        if d is not None:
            d.discard(block.depth)
            if block.depth < self.prefix[s]:
                self.prefix[s] = block.depth

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        protect = self.waiting_sessions
        held = []
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid = e[2]
            if idle.get(bid) != e[3]:
                continue
            if e[4] is not None and e[4] in protect:
                held.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        i = 0
        while len(victims) < n and i < len(held):
            del idle[held[i][2]]
            victims.append(held[i][2])
            i += 1
        self.protected += len(held) - i
        for e in held[i:]:
            heapq.heappush(heap, e)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        bs = self.block_size
        prefix = self.prefix
        busy = running >= HOLD_RUNNING
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-1e18, i))
                continue
            cached = prefix.get(w.session, 0) * bs if w.session is not None else 0
            work = max(w.prompt_tokens - max(cached, w.computed_tokens), 0)
            age = now - w.first_seen
            if busy and work > HOLD_WORK and age < HOLD_MAX_WAIT:
                self.held += 1
                continue
            keys.append((work - AGE_TOKENS_PER_MS * age, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        e = self.err
        return {"protected": self.protected, "held": self.held,"gaps_scored": e[2],
                "mae_session": round(e[0] / max(e[2], 1)),
                "mae_default": round(e[1] / max(e[2], 1))}
