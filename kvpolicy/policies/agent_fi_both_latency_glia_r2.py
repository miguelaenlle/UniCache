"""Joint policy: LRU eviction that spares sessions with a queued request;
least-uncached-work-first admission with aging."""
from kvpolicy.api import Policy as Base

AGE_MS = 60000.0
COLD_MS = 20000.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}  # block id -> session, insertion-ordered: oldest idle first
        self.cold = {}  # same order; unshared blocks of one-request sessions -> (session, idle since)
        self.waiting_sessions = set()
        self.sess_blocks = {}  # session -> prompt blocks it computed still cached
        self.sess_seen = {}    # session -> requests seen in queue
        self.seen = set()
        self.s_cold = 0
        self.s_protected = 0

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1

    def on_idle(self, block, now):
        # Unshared blocks (never hit) of a session that has sent one request
        # are likely dead: evict them first once idle for COLD_MS.
        s = block.session
        if block.hits == 0 and s is not None and self.sess_seen.get(s, 0) <= 1:
            self.cold[block.id] = (s, now)
        else:
            self.idle[block.id] = s

    def _drop(self, bid):
        self.idle.pop(bid, None)
        self.cold.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        if not block.is_output and block.session is not None:
            self.sess_blocks[block.session] -= 1
        self._drop(block.id)

    def select_victims(self, n, now):
        # Old cold blocks, then LRU, then young cold blocks; blocks of sessions
        # with a request in the queue go last: that request is about to reuse them.
        victims, held, ws = [], [], self.waiting_sessions
        cut = now - COLD_MS
        for bid, (sess, t) in self.cold.items():
            if len(victims) >= n or t > cut:
                break
            if sess in ws:
                held.append(bid)
                self.s_protected += 1
            else:
                victims.append(bid)
                self.s_cold += 1
        if len(victims) >= n:
            return victims
        for bid, sess in self.idle.items():
            if len(victims) >= n:
                return victims
            if sess is not None and sess in ws:
                held.append(bid)
                self.s_protected += 1
            else:
                victims.append(bid)
        if len(victims) < n:
            for bid, (sess, t) in self.cold.items():
                if len(victims) >= n:
                    return victims
                if t > cut and sess not in ws:
                    victims.append(bid)
        victims.extend(held[:n - len(victims)])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sessions = {w.session for w in waiting if w.session is not None}
        for w in waiting:
            if w.request not in self.seen:
                self.seen.add(w.request)
                if w.session is not None:
                    self.sess_seen[w.session] = self.sess_seen.get(w.session, 0) + 1
        # Least uncached prompt first; anyone waiting over AGE_MS goes first, FCFS.
        sb, bs = self.sess_blocks, self.block_size

        def work(i):
            w = waiting[i]
            return max(0, w.prompt_tokens - bs * sb.get(w.session, 0))

        old = [i for i, w in enumerate(waiting) if now - w.first_seen > AGE_MS]
        rest = [i for i, w in enumerate(waiting) if now - w.first_seen <= AGE_MS]
        rest.sort(key=work)
        return old + rest

    def stats(self):
        return {"cold_evicted": self.s_cold, "protected_skips": self.s_protected}
