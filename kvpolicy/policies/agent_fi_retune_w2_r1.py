"""Joint policy: output blocks evicted first, then prompt blocks by idle age with
a bonus for blocks that were reused (shared prefixes); queue ordered by
estimated uncached prompt work, with aging so long prompts are not starved."""
import heapq

from kvpolicy.api import Policy as Base

HIT_BONUS_MS = 0.0     # each reuse buys this much idle time (capped)
HIT_CAP = 3
FIRST_TURN_MS = 10000.0  # single-request sessions with long prompts look this much older
FIRST_TURN_MIN_BLOCKS = 128
TURN_MS = 0.0        # each earlier turn of the session buys this much idle time
TURN_CAP = 6
SHORT_BLOCKS = 32# sessions whose prompts stay under 512 tokens are not reused
AGE_MS = 1000.0          # waiting this long offsets ~TOK_PER_AGE uncached tokens
TOK_PER_AGE = 0.0
BIG_FIRST = True


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.heap = []
        self.idle = {}           # id -> stamp of live heap entry
        self.seq = 0
        self.sess_blocks = {}    # session -> cached prompt blocks
        self.block_sess = {}     # id -> session (prompt blocks only)
        self.out_evicted = 0
        self.prompt_evicted = 0
        self.nosess = 0
        self.sess_depth = {}     # session -> deepest prompt block seen + 1
        self.sess_reqs = {}      # session -> up to two request ids that cached blocks
        self.waiting_sess = set()
        self.protected = 0
        self.q_passes = 0
        self.run_hist = {}
        self.pre_seen = set()
        self.hit_idle = 0
        self.hit_hist = {}

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            reqs = self.sess_reqs.setdefault(block.session, set())
            if len(reqs) < TURN_CAP:
                reqs.add(block.request)
            if block.depth >= self.sess_depth.get(block.session, 0):
                self.sess_depth[block.session] = block.depth + 1
            self.block_sess[block.id] = block.session
            self.sess_blocks[block.session] = self.sess_blocks.get(block.session, 0) + 1

    def on_idle(self, block, now):
        self.seq += 1
        self.idle[block.id] = block.stamp
        if block.is_output:
            key = -1e18 + now
        elif self.sess_depth.get(block.session, 0) < SHORT_BLOCKS:
            key = -1e17 + now
            self.nosess += 1
        else:
            key = now + HIT_BONUS_MS * min(block.hits, HIT_CAP)
            nreq = len(self.sess_reqs.get(block.session, ()))
            if nreq < 2 and self.sess_depth.get(block.session, 0) >= FIRST_TURN_MIN_BLOCKS:
                key -= FIRST_TURN_MS
            key += TURN_MS * nreq
        heapq.heappush(self.heap, (key, self.seq, block.id, block.stamp))

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle and block.idle_since is not None:
            b = int((now - block.idle_since) // 10000)
            self.hit_hist[b] = self.hit_hist.get(b, 0) + 1

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if block.is_output:
            self.out_evicted += 1
        else:
            self.prompt_evicted += 1
        s = self.block_sess.pop(block.id, None)
        if s is not None:
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        # Blocks of sessions waiting in the queue are about to be reused: take
        # them only if nothing else is left.
        victims, heap, idle = [], self.heap, self.idle
        keep, ws, bsess = [], self.waiting_sess, self.block_sess
        while heap and len(victims) < n:
            e = heapq.heappop(heap)
            bid, stamp = e[2], e[3]
            if idle.get(bid) != stamp:
                continue
            if ws and bsess.get(bid) in ws:
                keep.append(e)
                continue
            del idle[bid]
            victims.append(bid)
        for e in keep:
            if len(victims) < n:
                del idle[e[2]]
                victims.append(e[2])
            else:
                heapq.heappush(heap, e)
        self.protected += len(keep)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        self.waiting_sess = {w.session for w in waiting if w.session is not None}
        if waiting:
            self.q_passes += 1
            self.run_hist[running] = self.run_hist.get(running, 0) + 1
            for w in waiting:
                if w.preempted and w.request not in self.pre_seen:
                    self.pre_seen.add(w.request)
        if len(waiting) < 2:
            return list(range(len(waiting)))
        bs = self.block_size
        sb = self.sess_blocks

        def cost(i):
            w = waiting[i]
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            todo = max(0, w.prompt_tokens - w.computed_tokens - cached)
            return todo - TOK_PER_AGE * (now - w.first_seen) / AGE_MS

        return sorted(range(len(waiting)), key=cost, reverse=BIG_FIRST)

    def stats(self):
        return {"out_evicted": self.out_evicted, "prompt_evicted": self.prompt_evicted,
                "sessions_cached": len(self.sess_blocks), "nosess_idle": self.nosess, "protected": self.protected, "q_passes": self.q_passes,
                "preempted": len(self.pre_seen), "running_when_queued": dict(sorted(self.run_hist.items())),
                "hit_idle_age_10s": dict(sorted(self.hit_hist.items()))}
