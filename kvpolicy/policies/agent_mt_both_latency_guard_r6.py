"""Joint policy.

Eviction, cheapest loss first, least recently idle first within a class:
  0 generated-token blocks (never reused),
  1 prompt blocks nobody has reused (measured: almost never reused later),
  2 prompt blocks recomputed after an eviction (a ghost list of evicted
    hashes spots them) but not reused since,
  3 prompt blocks that have been reused (shared prefixes).
Idle blocks of a session with a request in the queue are kept back until
nothing else is left: that request is about to reuse them.

Admission: fewest expected uncached prompt tokens first, with aging. The
cached part is learned per class (prompt-length bucket, first turn or
follow-up) from the depth at which each request starts computing; a
follow-up also counts its session's resident blocks."""
import heapq
from collections import Counter

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.ghost = {}  # hash of an evicted prompt block -> None, oldest first
        self.ghost_cap = 8 * capacity_blocks
        self.reborn = set()  # ids of blocks recomputed after an eviction
        self.sess_blocks = Counter()  # session -> its resident prompt blocks
        self.pinned = {}  # session waiting in the queue -> its held-back heap entries
        self.waiting_sessions = set()
        self.pin = params.get("pin", False)
        # queue
        self.age = params.get("age", 0.5)  # tokens of priority per ms waited
        self.hit_weight = params.get("hit_weight", 0.9)
        self.hit_ema = params.get("hit_ema", 0.1)
        self.hit = {}  # class -> recency-weighted cached prefix, tokens
        self.sess_n = Counter()  # session -> requests seen
        self.turn = {}  # request -> its turn in the session
        self.cls_of = {}  # request -> class, until it starts computing
        self.c = Counter()

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            return
        self.sess_blocks[block.session] += 1
        cls = self.cls_of.pop(block.request, None)
        if cls is not None:  # first block it computes: the rest was cached
            h = block.depth * self.block_size
            old = self.hit.get(cls)
            self.hit[cls] = h if old is None else old + self.hit_ema * (h - old)
        if block.hash in self.ghost:
            del self.ghost[block.hash]
            self.reborn.add(block.id)

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            k = 0
        elif block.hits == 0:
            k = 2 if block.id in self.reborn else 1
        else:
            k = 3
        heapq.heappush(self.heap, (k, self.seq, block.id, block.stamp, block.session))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.reborn.discard(block.id)
        if not block.is_output:
            s = block.session
            self.sess_blocks[s] -= 1
            if self.sess_blocks[s] <= 0:
                del self.sess_blocks[s]
            gh = self.ghost
            gh[block.hash] = None
            if len(gh) > self.ghost_cap:
                del gh[next(iter(gh))]

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        ws, pinned = self.waiting_sessions, self.pinned
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            if idle.get(e[2]) != e[3]:
                continue
            if e[0] and e[4] in ws:
                pinned.setdefault(e[4], []).append(e)
                continue
            del idle[e[2]]
            victims.append(e[2])
        if len(victims) < n and pinned:  # nothing else left
            self.c["pinned_evicted"] += 1
            for s in list(pinned):
                for e in pinned.pop(s):
                    heapq.heappush(heap, e)
            ws.clear()
            victims += self.select_victims(n - len(victims), now)
        return victims

    # ---- queue ----
    def _cost(self, w):
        """Expected uncached prompt tokens."""
        cls = self.cls_of.get(w.request)
        if cls is None:
            turn = self.turn.get(w.request)
            if turn is None:
                self.sess_n[w.session] += 1
                turn = self.turn[w.request] = self.sess_n[w.session]
            cls = (min(w.prompt_tokens // 1024, 32), turn > 1)
            self.cls_of[w.request] = cls
        hit = self.hit.get(cls, 0.0)
        if cls[1]:  # follow-up: its earlier prompt may still be cached
            own = min(self.sess_blocks.get(w.session, 0) * self.block_size, w.prompt_tokens)
            if own > hit:
                hit = own
        return max(w.prompt_tokens - self.hit_weight * hit, 0.0)

    def order(self, waiting, running, now):
        sb = self.sess_blocks
        ws = {w.session for w in waiting if w.session in sb} if self.pin else set()
        pinned = self.pinned
        for s in [s for s in pinned if s not in ws]:
            for e in pinned.pop(s):
                heapq.heappush(self.heap, e)
        self.waiting_sessions = ws
        if not waiting:
            return []
        a = self.age
        keys = [self._cost(w) - a * (now - w.first_seen) for w in waiting]
        return sorted(range(len(waiting)), key=lambda i: keys[i])

    def stats(self):
        return {"c": dict(self.c),
                "hit_by_class": {"%d%s" % (k[0], "f" if k[1] else ""): round(v) for k, v in sorted(self.hit.items())}}
