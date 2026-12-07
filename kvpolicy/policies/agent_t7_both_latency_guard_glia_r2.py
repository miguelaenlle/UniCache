"""Joint policy.

Eviction, in this order:
  1. generated-token blocks (never reused);
  2. dead prompt blocks: when a session's new request starts computing at depth
     d, that session's older idle blocks at depth >= d belong to a prefix the
     session has left;
  3. prompt blocks least recently used, skipping blocks of sessions that have a
     request waiting in the queue (those only if nothing else is left).
Admission: cheapest first by estimated uncached prompt tokens, with aging;
anyone waiting longer than MAX_WAIT goes first in arrival order. A request whose
aged uncached estimate x running count exceeds HOLD_COST is held back, since
its prefill would slow every running decoder."""
import heapq
from itertools import islice

from kvpolicy.api import Policy as Base

TOKENS_PER_MS = 2.0   # aging: one ms of waiting is worth this many uncached tokens
HOLD_COST = 36864    # 32768: 1931 / 40960: 1870 / 49152: 1876 / 65536: 1981 / 98304: 2032


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}   # idle generated-token blocks, oldest first
        self.dead = {}       # idle prompt blocks off their session's current prefix
        self.idle = {}       # other idle prompt blocks -> seq of their live heap entry
        self.heap = []       # (key, seq, block id)
        self.seq = 0
        self.sess_of = {}    # idle prompt block id -> session
        self.sess_idle = {}  # session -> {idle prompt block id: (depth, request)}
        self.last_req = {}   # session -> latest request seen computing blocks
        self.resident = {}   # session -> resident prompt blocks
        self.waiting_sessions = set()
        self.ev_out = 0
        self.ev_dead = 0
        self.ev_prompt = 0
        self.skipped = 0
        self.held_back = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if block.is_output or s is None:
            return
        self.resident[s] = self.resident.get(s, 0) + 1
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            si = self.sess_idle.get(s)
            if si:
                d, r = block.depth, block.request
                for bid, (bd, br) in list(si.items()):
                    if bd >= d and br != r:
                        del si[bid]
                        self.sess_of.pop(bid, None)
                        if self.idle.pop(bid, None) is not None:
                            self.dead[bid] = None

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
            return
        self.seq += 1
        self.idle[block.id] = self.seq
        heapq.heappush(self.heap, (now, self.seq, block.id))
        s = block.session
        self.sess_of[block.id] = s
        if s is not None:
            si = self.sess_idle.get(s)
            if si is None:
                si = self.sess_idle[s] = {}
            si[block.id] = (block.depth, block.request)

    def _drop(self, bid):
        self.idle.pop(bid, None)
        self.idle_out.pop(bid, None)
        self.dead.pop(bid, None)
        s = self.sess_of.pop(bid, None)
        if s is not None:
            si = self.sess_idle.get(s)
            if si is not None:
                si.pop(bid, None)
                if not si:
                    del self.sess_idle[s]

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        if block.is_output:
            self.ev_out += 1
        else:
            if block.id in self.dead:
                self.ev_dead += 1
            else:
                self.ev_prompt += 1
            s = block.session
            if s is not None:
                self.resident[s] = self.resident.get(s, 1) - 1
        self._drop(block.id)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.dead, n - len(v)))
        if len(v) >= n:
            return v
        need = n - len(v)
        ws, so = self.waiting_sessions, self.sess_of
        heap, idle = self.heap, self.idle
        held = []
        while need and heap:
            key, seq, bid = heapq.heappop(heap)
            if idle.get(bid) != seq:
                continue  # stale entry
            if ws and so.get(bid) in ws:
                held.append((key, seq, bid))
                continue
            del idle[bid]  # not chosen twice; on_evicted finds it gone
            v.append(bid)
            need -= 1
        if need:  # only protected blocks remain: fall back to them, oldest first
            for _, _, bid in held[:need]:
                del idle[bid]
                v.append(bid)
            held = held[need:]
        self.skipped += len(held)
        for _, _, bid in held:  # protected blocks go back as if just idle
            self.seq += 1
            idle[bid] = self.seq
            heapq.heappush(heap, (now, self.seq, bid))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        res, bs = self.resident, self.block_size
        rest = []
        for i, w in enumerate(waiting):
            cached = res.get(w.session, 0) * bs if w.session is not None else 0
            unc = max(w.prompt_tokens - cached, 0)
            rest.append((unc - TOKENS_PER_MS * (now - w.first_seen), i))
        rest.sort()
        if running:  # hold back prefills that would slow many decoders
            lim = HOLD_COST / running
            kept = [i for k, i in rest if k <= lim]
            self.held_back += len(rest) - len(kept)
            return kept
        return [i for _, i in rest]

    def stats(self):
        return {"ev_out": self.ev_out, "ev_dead": self.ev_dead, "ev_prompt": self.ev_prompt,
                "skipped": self.skipped, "held_back": self.held_back}
