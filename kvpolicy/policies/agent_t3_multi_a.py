"""Evict generated-token blocks before any prompt block; otherwise LRU.

Output blocks are never reused (follow-up prompts do not contain generated
text), so every idle output block goes before any prompt block. Among prompt
blocks the order is the time they turned idle (seq keeps a request's tail
before its head).
"""
import statistics

from kvpolicy.policies._heap import HeapPolicy

SAMPLE_EVERY = 10
SAMPLE_CAP = 5000


def _bucket(x, edges):
    # edges are upper bounds (inclusive) of all but the last bucket
    for i, e in enumerate(edges):
        if x <= e:
            return i
    return len(edges)


def _pcts(xs):
    if len(xs) < 2:
        return {}
    q = statistics.quantiles(xs, n=10)
    return {"p10": round(q[0], 1), "p50": round(statistics.median(xs), 1),
            "p90": round(q[8], 1), "n": len(xs)}


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.cached_output = 0
        self.cached_prompt = 0
        self.hits_total = 0
        self.hits_on_idle = 0
        self.first_hits = 0
        self.repeat_hits = 0
        self.hit_depth = [0] * 5       # 0, 1-3, 4-15, 16-63, 64+
        self.evict_hits = [0] * 4      # 0, 1, 2-4, 5+ (prompt blocks)
        self.hit_seen = set()          # cached block ids hit at least once
        self.n_gap = 0
        self.reuse_gap = []
        self.n_age = 0
        self.evict_age = []

    def key(self, block, now):
        return (0 if block.is_output else 1, now)

    def on_cached(self, block, now):
        if block.is_output:
            self.cached_output += 1
        else:
            self.cached_prompt += 1

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.hits_total += 1
        self.hit_depth[_bucket(block.depth, (0, 3, 15, 63))] += 1
        if block.id in self.hit_seen:
            self.repeat_hits += 1
        else:
            self.first_hits += 1
            self.hit_seen.add(block.id)
        if was_idle:
            self.hits_on_idle += 1
            if block.idle_since is not None:
                self.n_gap += 1
                if self.n_gap % SAMPLE_EVERY == 0 and len(self.reuse_gap) < SAMPLE_CAP:
                    self.reuse_gap.append(now - block.idle_since)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.hit_seen.discard(block.id)
        if block.is_output:
            return
        self.evict_hits[_bucket(block.hits, (0, 1, 4))] += 1
        if block.idle_since is not None:
            self.n_age += 1
            if self.n_age % SAMPLE_EVERY == 0 and len(self.evict_age) < SAMPLE_CAP:
                self.evict_age.append(now - block.idle_since)

    def stats(self):
        return {
            "cached_output": self.cached_output,
            "cached_prompt": self.cached_prompt,
            "hits_total": self.hits_total,
            "hits_on_idle": self.hits_on_idle,
            "first_hits": self.first_hits,
            "repeat_hits": self.repeat_hits,
            "hit_depth_hist": dict(zip(("0", "1-3", "4-15", "16-63", "64+"), self.hit_depth)),
            "hit_count_hist": dict(zip(("0", "1", "2-4", "5+"), self.evict_hits)),
            "reuse_gap_ms": _pcts(self.reuse_gap),
            "idle_age_at_evict_ms": _pcts(self.evict_age),
        }
