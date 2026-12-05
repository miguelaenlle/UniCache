"""Session-aware joint policy.

Queue: requests from sessions already seen (turn 2+) go first, since only
multi-turn sessions are scored and their prompts mostly hit the cache; the
rest follow shortest prompt first.

Cache: evict generated-token blocks first (never reused), then prompt blocks
of sessions seen only once, then blocks of multi-turn sessions; within a
tier, least recently idle first."""
import heapq

from kvpolicy.api import Policy as Base

AGING = 0.0  # prompt tokens of priority gained per ms of waiting
MAX_RUNNING = 32
SHORT = 256  # turn-1 prompts this short often start multi-turn sessions
RESERVE = 2  # running slots kept for known or likely multi-turn requests


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}  # id -> stamp of the live heap entry
        self.seq = 0
        self.turns = {}  # session -> requests seen
        self.seen = set()
        self.st = {"none_session": 0, "requests": 0, "w0": {}}
        self.lost = {}
        self.first_len = {}
        self.st["ret_len"] = {}
        self.st["all_len"] = {}
        self.pending = {}
        self.last = {}

    # ---- cache ----
    def key(self, block, now):
        if block.is_output:
            return (0, now)
        if self.turns.get(block.session, 0) >= 2 or block.hits > 0:
            return (3, now)
        if self.first_len.get(block.session, 0) < SHORT:
            return (2, now)
        return (1, now)

    def on_cached(self, block, now):
        p = self.pending.pop(block.request, None)
        if p is not None:
            cls, t0 = p
            st = self.st
            st["wait_n%d" % cls] = st.get("wait_n%d" % cls, 0) + 1
            st["wait_ms%d" % cls] = st.get("wait_ms%d" % cls, 0) + now - t0

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        heapq.heappush(self.heap, (self.key(block, now), self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output:
            s = block.session
            self.lost[s] = self.lost.get(s, 0) + 1

    def select_victims(self, n, now):
        victims, heap, idle = [], self.heap, self.idle
        while heap and len(victims) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if idle.get(bid) == stamp:
                del idle[bid]
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        turns, seen = self.turns, self.seen
        st = self.st
        for w in waiting:
            if w.request not in seen:
                seen.add(w.request)
                if w.session in self.last:
                    st["lost_before_return"] = st.get("lost_before_return", 0) + self.lost.pop(w.session, 0)
                    if turns.get(w.session) == 1:
                        p = self.first_len[w.session]
                        b = p // 256
                        st["ret_len"][b] = st["ret_len"].get(b, 0) + 1
                else:
                    self.first_len[w.session] = w.prompt_tokens
                    b = w.prompt_tokens // 256
                    st["all_len"][b] = st["all_len"].get(b, 0) + 1
                self.last[w.session] = now
                cls = 0 if w.session in turns else 1 if w.prompt_tokens < SHORT else 2
                self.pending[w.request] = (cls, now)
                st["plen%d" % cls] = st.get("plen%d" % cls, 0) + w.prompt_tokens
                self.st["requests"] += 1
                if w.session is None:
                    self.st["none_session"] += 1
                else:
                    turns[w.session] = turns.get(w.session, 0) + 1
        keyed = []
        free = MAX_RUNNING - running
        for i, w in enumerate(waiting):
            multi = w.session is not None and turns.get(w.session, 0) >= 2
            cost = w.prompt_tokens - w.computed_tokens - AGING * (now - w.first_seen)
            likely = multi or w.prompt_tokens < SHORT
            keyed.append((0 if multi else 1, cost, likely, i))
        keyed.sort()
        out = []
        for k in keyed:
            if not k[2]:
                # a turn 1 unlikely to continue: leave RESERVE slots for likely sessions
                if free <= RESERVE:
                    continue
            out.append(k[3])
            free -= 1
        return out

    def stats(self):
        return dict(self.st, sessions=len(self.turns),
                    multi=sum(1 for v in self.turns.values() if v >= 2))
