"""Joint policy: session-aware eviction plus cache-aware admission.

Eviction order:
  1. generated-token blocks (never reused);
  2. "stale" prompt blocks: idle blocks of a session whose waiting request has
     just been admitted (what it reused was taken out of the idle set, so what
     is left idle is past the point where its new prompt diverged);
  3. prompt blocks with no session, then other prompt blocks, least recently
     idle first;
  4. last, blocks of sessions that have a request waiting in the queue (their
     next prompt is about to reuse them); sessions last in the queue go first.

Admission: first come first served, nudged towards requests whose session has
blocks cached (key = missing tokens * PREFILL_MS - time waited). A request
whose uncached part would not fit without evicting waiting sessions' blocks is
held back, so it neither blocks the head of the queue nor thrashes the cache,
until it has waited HOLD_MS.
"""
from collections import Counter

from kvpolicy.api import Policy as Base

PREFILL_MS = 0.1
HOLD_MS = 5000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}      # tier 1: idle output blocks, oldest first
        self.stale = {}         # tier 2: bid -> session
        self.anon = {}          # tier 3a: idle prompt blocks with no session
        self.idle = {}          # tier 3b: bid -> session, oldest first
        self.pidle = {}         # tier 4: protected
        self.sess_idle = {}     # session -> {bid: None} idle prompt blocks
        self.cached = {}        # session -> number of cached prompt blocks
        self.depths = {}        # session -> Counter of cached prompt-block depths
        self.prefix = {}        # session -> [lower bound on cached prefix, needs rescan]
        self.live = 0           # blocks in the cache (prompt and output)
        self.protect = set()    # sessions with a waiting request
        self.queue_order = []   # their sessions, in the order last returned
        self.n_stale = 0
        self.n_prot_evict = 0
        self.n_held = 0

    # ---- cache ----
    def on_cached(self, block, now):
        self.live += 1
        s = block.session
        if not block.is_output and s is not None:
            self.cached[s] = self.cached.get(s, 0) + 1
            d = block.depth
            self.depths.setdefault(s, Counter())[d] += 1
            p = self.prefix.get(s)
            if p is None:
                self.prefix[s] = [0, True]
            elif d == p[0]:
                p[1] = True

    def on_idle(self, block, now):
        bid = block.id
        if block.is_output:
            self.out_idle[bid] = None
            return
        s = block.session
        if s is None:
            self.anon[bid] = None
            return
        self.sess_idle.setdefault(s, {})[bid] = None
        if s in self.protect:
            self.pidle[bid] = s
        else:
            self.idle[bid] = s

    def _drop(self, block):
        bid = block.id
        self.out_idle.pop(bid, None)
        self.stale.pop(bid, None)
        self.idle.pop(bid, None)
        self.anon.pop(bid, None)
        self.pidle.pop(bid, None)
        si = self.sess_idle.get(block.session)
        if si is not None:
            si.pop(bid, None)
            if not si:
                del self.sess_idle[block.session]

    def on_hit(self, block, now, was_idle):
        self._drop(block)

    def on_evicted(self, block, now):
        self.live -= 1
        self._drop(block)
        s = block.session
        if not block.is_output and s is not None:
            c = self.cached.get(s, 0) - 1
            if c > 0:
                self.cached[s] = c
            else:
                self.cached.pop(s, None)
            d = block.depth
            dc = self.depths.get(s)
            if dc is not None:
                k = dc[d] - 1
                if k > 0:
                    dc[d] = k
                else:
                    del dc[d]
                    p = self.prefix[s]
                    if d < p[0]:
                        p[0] = d

    def _prefix_blocks(self, s):
        """Blocks of session s cached contiguously from the start."""
        p = self.prefix.get(s)
        if p is None:
            return 0
        if p[1]:
            dc, k = self.depths[s], p[0]
            while k in dc:
                k += 1
            p[0], p[1] = k, False
        return p[0]

    def select_victims(self, n, now):
        victims = []
        for tier in (self.out_idle, self.stale, self.anon, self.idle):
            for bid in tier:
                if len(victims) >= n:
                    return victims
                if tier is self.stale:
                    self.n_stale += 1
                victims.append(bid)
        if len(victims) >= n or not self.pidle:
            return victims
        # protected blocks: sessions admitted last go first, each tail first
        pidle = self.pidle
        for s in reversed(self.queue_order):
            for bid in self.sess_idle.get(s, ()):
                if bid in pidle:
                    if len(victims) >= n:
                        return victims
                    self.n_prot_evict += 1
                    victims.append(bid)
        if len(victims) < n:
            chosen = set(victims)
            for bid in pidle:
                if len(victims) >= n:
                    break
                if bid not in chosen:
                    victims.append(bid)
        return victims

    # ---- queue ----
    def _set_protect(self, new):
        old = self.protect
        if new == old:
            return
        idle, pidle, stale, sess_idle = self.idle, self.pidle, self.stale, self.sess_idle
        for s in new - old:
            for bid in sess_idle.get(s, ()):
                if idle.pop(bid, None) is not None or stale.pop(bid, None) is not None:
                    pidle[bid] = s
        for s in old - new:
            for bid in sess_idle.get(s, ()):
                if pidle.pop(bid, None) is not None:
                    stale[bid] = s
        self.protect = new

    def order(self, waiting, running, now):
        self._set_protect({w.session for w in waiting if w.session is not None})
        bs = self.block_size
        cached = self.cached
        keyed = []
        for i, w in enumerate(waiting):
            c = cached.get(w.session, 0) if w.session is not None else 0
            prefill = w.prompt_tokens - min(c * bs, w.prompt_tokens)
            keyed.append((prefill * PREFILL_MS - (now - w.first_seen), i))
        keyed.sort()
        # hold back requests whose uncached part would only fit by evicting
        # blocks other waiting sessions are about to reuse
        avail = (self.capacity_blocks - self.live + len(self.out_idle)
                 + len(self.stale) + len(self.anon) + len(self.idle))
        out = []
        for _, i in keyed:
            w = waiting[i]
            c = self._prefix_blocks(w.session) if w.session is not None else 0
            need = max(0, -(-w.prompt_tokens // bs) - c)
            if need <= avail or now - w.first_seen > HOLD_MS or w.preempted:
                out.append(i)
                avail -= need
            else:
                self.n_held += 1
        self.queue_order = [waiting[i].session for i in out if waiting[i].session is not None]
        return out

    def stats(self):
        return {
            "stale_evicted": self.n_stale,
            "protected_evicted": self.n_prot_evict,
            "held": self.n_held,
        }
