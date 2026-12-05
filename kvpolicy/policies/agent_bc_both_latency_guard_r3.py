"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks no
other request has reused (least recently idle first, so a prompt's tail goes
before its head), then reused (shared) prompt blocks, fewest hits first.

Admission: cheapest-first by the prompt a request must still compute (its
length minus what its session has cached), with aging so the tail does not
starve: each AGE_MS_PER_TOKEN ms of waiting is worth one token of cost."""
import heapq
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    AGE_MS_PER_TOKEN = 4.0
    LATE_MS = 1e12         # past this wait, aging speeds up ...
    LATE_TOKENS_PER_MS = 1.0   # ... by this many tokens of cost per ms
    HEADROOM_PER_RUNNING = 25  # keep this many blocks per running request to grow into

    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}     # idle output blocks, oldest first
        self.idle1 = {}        # same, of sessions seen for one turn only
        self.idle2 = {}        # same, of sessions seen for two turns
        self.idle = {}         # idle prompt blocks never reused, oldest first
        self.idle_shared = {}  # idle prompt blocks reused at least once: id -> stamp
        self.shared_heap = []  # (hits, seq, id, stamp): fewest hits, then oldest, go first
        self.seq = 0
        self.sess_blocks = defaultdict(int)  # session -> cached prompt blocks it computed
        self.sess_req = {}     # session -> latest request seen
        self.sess_turns = defaultdict(int)
        self.preempted_seen = set()
        self.in_cache = 0
        self.max_wait = 0.0
        self.st = defaultdict(int)

    # ---- cache ----
    def on_cached(self, block, now):
        self.in_cache += 1
        s = block.session
        if s is None:
            return
        if self.sess_req.get(s) != block.request:
            self.sess_req[s] = block.request
            self.sess_turns[s] += 1
        if not block.is_output:
            self.sess_blocks[s] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        elif block.hits > 0:
            self.seq += 1
            self.idle_shared[block.id] = block.stamp
            heapq.heappush(self.shared_heap, (block.hits, self.seq, block.id, block.stamp))
        else:
            if self.sess_turns.get(block.session, 0) <= 1:
                self.idle1[block.id] = None
            else:
                self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_out.pop(block.id, None)
        self.idle1.pop(block.id, None)
        self.idle2.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.idle_shared.pop(block.id, None)

    def on_evicted(self, block, now):
        self.in_cache -= 1
        self.idle_out.pop(block.id, None)
        self.idle1.pop(block.id, None)
        self.idle2.pop(block.id, None)
        self.idle.pop(block.id, None)
        self.idle_shared.pop(block.id, None)
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        out = []
        for d in (self.idle_out, self.idle1, self.idle2, self.idle):
            for bid in d:
                if len(out) >= n:
                    return out
                out.append(bid)
        heap, shared = self.shared_heap, self.idle_shared
        while heap and len(out) < n:
            _, _, bid, stamp = heapq.heappop(heap)
            if shared.get(bid) == stamp:
                del shared[bid]
                out.append(bid)
        return out

    # ---- queue ----
    def order(self, waiting, running, now):
        for w in waiting:
            if w.preempted and w.request not in self.preempted_seen:
                self.preempted_seen.add(w.request)
                self.st["preempted"] += 1
                self.st["preempted_tokens"] += w.prompt_tokens
            self.st["qlen_sum"] += 1
        self.st["order_calls_q"] += 1 if waiting else 0
        if not waiting:
            return []
        bs = self.block_size
        sb = self.sess_blocks
        age = self.AGE_MS_PER_TOKEN
        late, steep = self.LATE_MS, self.LATE_TOKENS_PER_MS
        keys = []
        for i, w in enumerate(waiting):
            s = w.session
            cached = sb.get(s, 0) * bs if s is not None else 0
            cost = w.prompt_tokens - min(cached, w.prompt_tokens)
            wait = now - w.first_seen
            if wait > self.max_wait:
                self.max_wait = wait
            pri = cost - wait / age
            if wait > late:
                pri -= (wait - late) * steep
            keys.append((0 if w.preempted else 1, pri, i))
        keys.sort()
        if running == 0:
            return [k[2] for k in keys]
        # admit only while the blocks held by running requests leave room for
        # them to grow; otherwise the engine would later preempt one
        idle = len(self.idle_out) + len(self.idle1) + len(self.idle2) + len(self.idle) + len(self.idle_shared)
        room = self.capacity_blocks - (self.in_cache - idle) - self.HEADROOM_PER_RUNNING * running
        res = []
        for k in keys:
            need = waiting[k[2]].prompt_tokens // bs + 1
            if need > room:
                self.st["held_passes"] += 1
                break
            room -= need
            res.append(k[2])
        return res

    def stats(self):
        d = dict(self.st)
        d["max_wait_ms"] = round(self.max_wait)
        d["sessions"] = len(self.sess_turns)
        return d
