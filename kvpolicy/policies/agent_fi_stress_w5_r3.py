"""Joint policy: session-aware eviction + shortest-uncached-work-first admission.

Eviction: output blocks go first (never reused). Prompt blocks are grouped by
session; sessions with a request waiting in the queue are protected; other
sessions are evicted least-recently-active first, deepest block first so the
surviving prefix stays usable.

Admission: estimate each waiting request's uncached prompt tokens from how many
prompt blocks its session has cached, and admit the cheapest first, with aging
so nobody waits too long.
"""
import heapq

from kvpolicy.api import Policy as Base

AGE_MS = 0.75  # one ms of waiting is worth this many uncached tokens / AGE_DIV
AGE_DIV = 1.0
STARVE_MS = 1e12
EVICT_LRU = True        # prompt blocks: plain LRU instead of session-ordered heap
PROTECT_WAITING = True
TWO_TIER = False        # evict never-reused prompt blocks before reused ones # skip blocks of sessions with a waiting request  # past this wait, admit in arrival order ahead of everyone


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}            # output blocks, insertion ordered
        self.heap = []                # (session_last, -depth, seq, id, stamp)
        self.idle = {}                # id -> stamp for prompt blocks in heap
        self.blocks = {}              # id -> Block (prompt, idle)
        self.seq = 0
        self.sess_last = {}           # session -> last activity time
        self.sess_cached = {}         # session -> max cached prompt depth+1
        self.waiting_sess = set()
        self.n_order = 0
        self.n_reheap = 0

    # ---- cache ----
    def on_cached(self, block, now):
        s = block.session
        if s is not None:
            self.sess_last[s] = now
            if not block.is_output:
                d = block.depth + 1
                if d > self.sess_cached.get(s, 0):
                    self.sess_cached[s] = d

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            return
        s = block.session
        last = self.sess_last.get(s, now) if s is not None else now
        self.seq += 1
        self.idle[block.id] = block.stamp
        self.blocks[block.id] = block
        heapq.heappush(self.heap, (last, -block.depth, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        if block.session is not None:
            self.sess_last[block.session] = now
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.blocks.pop(block.id, None)

    def on_evicted(self, block, now):
        self.out_idle.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.blocks.pop(block.id, None)
        s = block.session
        if s is not None and not block.is_output:
            c = self.sess_cached.get(s, 0)
            if block.depth < c:
                self.sess_cached[s] = block.depth

    def select_victims(self, n, now):
        victims = []
        for bid in self.out_idle:
            if len(victims) >= n:
                break
            victims.append(bid)
        if len(victims) >= n:
            return victims
        if EVICT_LRU:
            ws = self.waiting_sess if PROTECT_WAITING else ()
            blocks, held, reused = self.blocks, [], []
            for bid in self.idle:
                if len(victims) >= n:
                    break
                b = blocks.get(bid)
                if b is not None and b.session in ws:
                    held.append(bid)
                    continue
                if TWO_TIER and b is not None and b.hits > 0:
                    reused.append(bid)
                    continue
                victims.append(bid)
            for bid in reused:
                if len(victims) >= n:
                    break
                victims.append(bid)
            for bid in held:
                if len(victims) >= n:
                    break
                victims.append(bid)
            for bid in victims:
                self.idle.pop(bid, None)
            return victims
        heap, idle, protected = self.heap, self.idle, []
        ws = self.waiting_sess
        while heap and len(victims) < n:
            item = heapq.heappop(heap)
            bid, stamp = item[3], item[4]
            if idle.get(bid) != stamp:
                continue
            b = self.blocks.get(bid)
            s = b.session if b is not None else None
            # re-key if the session was active after this entry was made
            if s is not None:
                last = self.sess_last.get(s, item[0])
                if last > item[0]:
                    self.n_reheap += 1
                    heapq.heappush(heap, (last,) + item[1:])
                    continue
                if s in ws:
                    protected.append(item)
                    continue
            del idle[bid]
            victims.append(bid)
        for item in protected:
            if len(victims) < n:
                bid = item[3]
                if idle.get(bid) == item[4]:
                    del idle[bid]
                    victims.append(bid)
                    continue
            heapq.heappush(heap, item)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.n_order += 1
        bs = self.block_size
        sc = self.sess_cached
        ws = set()
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = 0
            if s is not None:
                ws.add(s)
                cached = min(sc.get(s, 0) * bs, w.prompt_tokens)
            work = w.prompt_tokens - cached - w.computed_tokens
            age = now - w.first_seen
            if age > STARVE_MS:
                keys.append((-1e12 - age, i))
            else:
                keys.append((work - age * AGE_MS / AGE_DIV, i))
        self.waiting_sess = ws
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"order_calls": self.n_order, "reheap": self.n_reheap}
