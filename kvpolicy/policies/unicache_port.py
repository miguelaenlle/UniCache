"""UniCache's eviction policy ("SimpleHYBRID" in xsyslab/UniCache, vllm/core/evictor.py),
re-implemented on this interface from its algorithm. Not the authors' code.

What it keeps from the original:
  - blocks are labelled by task, read from the session id (task labels: a labelled
    baseline, like task_aware, not something an agent is given);
  - queues: "evict first" (deepest block first), one LRU queue per multi-turn task, and one
    queue for single-turn prompts (deepest first, then fewest hits, then oldest);
  - "evict first" is emptied before anything else; otherwise the head of each queue is
    scored and the lowest score goes (deeper block on a tie):
        multi-turn    alpha[task] * (1 - lognormal_cdf(seconds since last access; mu, sigma))
        single-turn   alpha * clip(1 - prompt tokens up to this block / 2048, 0, 1) * exp(-seconds / 600)
    with the original's fitted (mu, sigma) per task;
  - alpha[task] follows each task's hit efficiency (its share of recent cache hits over its
    share of idle blocks), raised to 1/T, clipped and smoothed, as in the original.

Where it differs: the original takes cached tokens per request from the engine; here hits
are counted per block and grouped between request arrivals. `output_first=True` also sends
every generated-token block to "evict first" (the original does so for single-turn tasks only).
"""
import heapq
import math
from collections import deque

from kvpolicy.api import Policy as Base

# (mu, sigma) of ln(seconds between uses), from the original's TASK_CONFIG
LOGNORMAL = {"text": (4.77, 1.279), "agentic": (1.81, 1.092)}
FIRST_OFFSET_TOKENS = 2048
SINGLE_DECAY_S = 600.0
ALPHA_EVERY = 10
SMOOTH, T, CLIP_LO, CLIP_HI = 0.1, 0.2, 0.001, 10.0
HIT_WINDOW, CROSS_DECAY = 500, 0.95


def task_of(session):
    """-> "text" | "agentic" | "single" | "random" (single-turn tasks that go to evict-first)."""
    if not session:
        return "single"
    s = session.lower()
    if "sharegpt" in s:
        return "text"
    if "alfred" in s:
        return "agentic"
    if "apps" in s or "mind2web" in s:
        return "random"
    return "single"


def survival(seconds, mu, sigma):
    if seconds <= 0:
        return 1.0
    return 1.0 - 0.5 * (1.0 + math.erf((math.log(seconds) - mu) / (sigma * math.sqrt(2.0))))


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, output_first=False, **params):
        super().__init__(capacity_blocks, block_size)
        self.output_first = bool(output_first)
        self.queues = {"first": [], "single": [], "text": [], "agentic": []}
        self.live = {}                                  # block id -> (queue, stamp)
        self.count = {q: 0 for q in self.queues}        # live entries per queue
        self.info = {}                                  # block id -> (depth, last access s, hits)
        self.alpha = {"single": 1.0, "text": 1.0, "agentic": 1.0}
        self.hits = {q: deque(maxlen=HIT_WINDOW) for q in self.alpha}
        self.pending_hits = {q: 0 for q in self.alpha}
        self.last_req = None
        self.requests = 0
        self.alpha_at = 0
        self.seq = 0

    def _queue(self, block):
        task = task_of(block.session)
        if task == "random":
            return "first"
        if block.is_output and (self.output_first or task == "single"):
            return "first"
        return task

    def on_cached(self, block, now):
        if block.request != self.last_req and not block.is_output:  # a new request has reached the cache
            self.last_req = block.request
            self.requests += 1
            q = self._queue(block)
            if q in self.hits:
                self.hits[q].append(self.pending_hits[q] * self.block_size)
                self.pending_hits[q] = 0
                for other, d in self.hits.items():
                    if other != q:
                        for i in range(len(d)):
                            d[i] *= CROSS_DECAY

    def on_idle(self, block, now):
        q = self._queue(block)
        t = now / 1000.0
        self.seq += 1
        self.live[block.id] = (q, block.stamp)
        self.count[q] += 1
        self.info[block.id] = (block.depth, t, block.hits)
        if q == "first":
            key = (-block.depth, t)
        elif q == "single":
            key = (-block.depth, block.hits, t)
        else:
            key = (t, -block.depth)
        heapq.heappush(self.queues[q], (key, self.seq, block.id, block.stamp))

    def _drop(self, block):
        entry = self.live.pop(block.id, None)
        if entry is not None:
            self.count[entry[0]] -= 1
        self.info.pop(block.id, None)

    def on_hit(self, block, now, was_idle):
        q = self._queue(block)
        if q in self.pending_hits and not block.is_output:
            self.pending_hits[q] += 1
        self._drop(block)

    def on_evicted(self, block, now):
        self._drop(block)

    def _head(self, q):
        heap = self.queues[q]
        while heap:
            _, _, bid, stamp = heap[0]
            if self.live.get(bid) == (q, stamp):
                return bid
            heapq.heappop(heap)
        return None

    def _score(self, q, bid, now_s):
        depth, last, _ = self.info[bid]
        elapsed = int(now_s - last)
        if q == "single":
            offset = min(1.0, max(0.0, 1.0 - (depth + 1) * self.block_size / FIRST_OFFSET_TOKENS))
            return offset * self.alpha[q] * math.exp(-elapsed / SINGLE_DECAY_S)
        mu, sigma = LOGNORMAL[q]
        return self.alpha[q] * survival(elapsed, mu, sigma)

    def _update_alpha(self):
        total_hits = sum(sum(d) for d in self.hits.values())
        idle = sum(self.count[q] for q in self.alpha)
        if total_hits <= 0 or idle <= 0:
            return
        eff = {q: (sum(self.hits[q]) / total_hits) / (self.count[q] / idle) for q in self.alpha if self.count[q] > 0}
        if len(eff) < 2:
            return
        mean = sum(eff.values()) / len(eff)
        if mean <= 0:
            return
        scaled = {q: (e / mean) ** (1.0 / T) for q, e in eff.items()}
        m = sum(scaled.values()) / len(scaled)
        sd = (sum((v - m) ** 2 for v in scaled.values()) / len(scaled)) ** 0.5
        lo, hi = max(CLIP_LO, m - 2 * sd), min(CLIP_HI, m + 2 * sd)
        for q, v in scaled.items():
            self.alpha[q] = SMOOTH * self.alpha[q] + (1.0 - SMOOTH) * min(max(v, lo), hi)

    def select_victims(self, n, now):
        if self.requests - self.alpha_at >= ALPHA_EVERY:
            self.alpha_at = self.requests
            self._update_alpha()
        now_s = now / 1000.0
        victims = []
        while len(victims) < n:
            bid = self._head("first")
            if bid is None:
                best = None
                for q in ("single", "text", "agentic"):
                    head = self._head(q)
                    if head is None:
                        continue
                    cand = (self._score(q, head, now_s), -self.info[head][0], q, head)
                    if best is None or cand < best:
                        best = cand
                if best is None:
                    break
                bid, q = best[3], best[2]
            else:
                q = "first"
            heapq.heappop(self.queues[q])
            del self.live[bid]  # not chosen twice; on_evicted will find it gone
            self.count[q] -= 1
            victims.append(bid)
        return victims

    def stats(self):
        return {"alpha": {q: round(a, 3) for q, a in self.alpha.items()}, "idle": dict(self.count), "requests": self.requests}
