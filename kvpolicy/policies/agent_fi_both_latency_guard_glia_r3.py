"""Joint policy: LRU eviction (generated-token blocks first), cache-aware
shortest-prefill-first admission with aging.

Eviction: output blocks are never reused, so they go first; then prompt
blocks of sessions with no request in the waiting queue; prompt blocks a
queued request will reuse go last. LRU (vLLM's idle order) within each tier.
Admission: sort waiting requests by first_seen + ALPHA * estimated uncached
prompt tokens. The estimate subtracts the prompt blocks of the same session
still in the cache. Aging is implicit: a request's key is fixed, so anything
waiting long enough overtakes newer cheap requests."""
from kvpolicy.api import Policy as Base

ALPHA_MS_PER_TOKEN = 1.5
STARVE_MS = 26000.0  # past this wait, a request goes ahead of all non-starved ones


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # insertion-ordered: oldest idle first
        self.idle = {}
        self.sess_cached = {}  # session -> prompt blocks in cache
        self.wsess = set()  # sessions with a request in the waiting queue

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None and not block.is_output:
            self.sess_cached[s] = self.sess_cached.get(s, 0) + 1

    def on_idle(self, block, now):
        (self.idle_out if block.is_output else self.idle)[block.id] = block.session

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_cached.get(s, 0) - 1
            if c > 0:
                self.sess_cached[s] = c
            else:
                self.sess_cached.pop(s, None)

    def select_victims(self, n, now):
        # output blocks, then prompt blocks of sessions nobody is waiting for,
        # then prompt blocks a queued request will reuse; LRU within each
        victims = []
        for bid in self.idle_out:
            if len(victims) >= n:
                break
            victims.append(bid)
        held = []
        ws = self.wsess
        for bid, s in self.idle.items():
            if len(victims) >= n:
                break
            if s is not None and s in ws:
                held.append(bid)
            else:
                victims.append(bid)
        victims.extend(held[:n - len(victims)])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.wsess = {w.session for w in waiting if w.session is not None}
        sc, bs = self.sess_cached, self.block_size
        keys = []
        for i, w in enumerate(waiting):
            if w.preempted:
                keys.append((-1e18, i))  # preempted: straight back in
                continue
            if now - w.first_seen > STARVE_MS:
                keys.append((w.first_seen - 1e12, i))  # starved: oldest first
                continue
            cached = sc.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(0, w.prompt_tokens - cached)
            keys.append((w.first_seen + ALPHA_MS_PER_TOKEN * cost, i))
        keys.sort()
        return [i for _, i in keys]
