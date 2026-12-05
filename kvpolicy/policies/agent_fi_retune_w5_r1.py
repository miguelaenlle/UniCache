"""Output blocks first, then LRU eviction; admission by smallest estimated
uncached prefill (preempted requests first, with an aging guard)."""
from itertools import islice

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}  # generated-token blocks: never reused, evict first
        self.idle = {}      # insertion-ordered: oldest idle first
        self.sess_blocks = {}  # session -> cached prompt blocks
        self.age_ms = params.get("age_ms", 1e9)
        self.reordered = 0
        self.held = 0
        self.bucket = params.get("bucket", True)
        self.size_w = params.get("size_w", 1.0)
        self.nonempty = 0
        self.run_hist = {}
        self.qlen_hist = {}
        self.out_evicted = 0
        self.prompt_evicted = 0
        self.hold_running = params.get("hold_running", 20)
        self.hold_tokens = params.get("hold_tokens", 8192)
        self.hold_ms = params.get("hold_ms", 300.0)

    # ---- cache ----
    def on_cached(self, block, now):
        if not block.is_output and block.session is not None:
            s = block.session
            self.sess_blocks[s] = self.sess_blocks.get(s, 0) + 1

    def on_idle(self, block, now):
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_out.pop(block.id, None)
        self.idle.pop(block.id, None)
        if block.is_output:
            self.out_evicted += 1
        else:
            self.prompt_evicted += 1
        if not block.is_output and block.session is not None:
            s = block.session
            c = self.sess_blocks.get(s, 0) - 1
            if c > 0:
                self.sess_blocks[s] = c
            else:
                self.sess_blocks.pop(s, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v.extend(islice(self.idle, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        bs = self.block_size
        sb = self.sess_blocks

        def key(i):
            w = waiting[i]
            if w.preempted:
                return (0, w.first_seen)
            if now - w.first_seen > self.age_ms:
                return (1, w.first_seen)
            cached = sb.get(w.session, 0) * bs if w.session is not None else 0
            cost = max(w.prompt_tokens - cached, 0) + self.size_w * w.prompt_tokens
            if self.bucket:
                return (2, int(max(w.prompt_tokens - cached, 0) // 8192), w.first_seen)
            return (2, cost)

        if waiting:
            self.nonempty += 1
            self.run_hist[running // 4] = self.run_hist.get(running // 4, 0) + 1
            self.qlen_hist[len(waiting)] = self.qlen_hist.get(len(waiting), 0) + 1
        out = sorted(range(len(waiting)), key=key)
        if running >= self.hold_running:
            kept = []
            for i in out:
                w = waiting[i]
                cached = sb.get(w.session, 0) * bs if w.session is not None else 0
                if (not w.preempted and w.prompt_tokens - cached > self.hold_tokens
                        and now - w.first_seen < self.hold_ms):
                    self.held += 1
                    continue
                kept.append(i)
            out = kept
        if out != list(range(len(waiting))):
            self.reordered += 1
        return out

    def stats(self):
        return {"reordered": self.reordered, "held": self.held, "nonempty": self.nonempty,
                "run_hist": self.run_hist, "qlen_hist": self.qlen_hist,
                "out_evicted": self.out_evicted, "prompt_evicted": self.prompt_evicted,
                "sessions": len(self.sess_blocks)}
