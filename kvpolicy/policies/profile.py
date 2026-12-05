"""LRU that measures the traffic (for the data pack handed to agents). Eviction order is plain LRU."""
from collections import Counter, defaultdict
from itertools import islice

from kvpolicy.api import Policy as Base


def pcts(xs, qs=(0.5, 0.9, 0.99)):
    xs = sorted(xs)
    return {f"p{int(q * 100)}": round(xs[min(len(xs) - 1, int(q * len(xs)))], 1) for q in qs} if xs else {}


def bucket(x, edges):
    for e in edges:
        if x < e:
            return f"<{e}"
    return f">={edges[-1]}"


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle = {}
        self.turns = defaultdict(int)       # session -> requests so far
        self.last_req = {}                  # session -> latest request id
        self.last_idle = {}                 # session -> when its latest prompt block turned idle
        self.gaps = defaultdict(list)       # turn bucket -> seconds between a session's requests
        self.req_blocks = defaultdict(int)  # request -> prompt blocks it computed
        self.req_turn = {}
        self.blocks = Counter()
        self.idle_by_depth, self.hit_by_depth = Counter(), Counter()
        self.reuse_gap = []                 # seconds a prompt block sat idle before it was reused
        self.evict_age = []                 # seconds a prompt block sat idle before it was evicted

    def on_cached(self, block, now):
        self.blocks["output" if block.is_output else "prompt"] += 1
        s = block.session
        if s is None or block.is_output:
            return
        if self.last_req.get(s) != block.request:
            self.last_req[s] = block.request
            self.turns[s] += 1
            self.req_turn[block.request] = self.turns[s]
            if s in self.last_idle and len(self.gaps["all"]) < 200000:
                gap = (now - self.last_idle[s]) / 1000.0
                self.gaps["all"].append(gap)
                k = self.turns[s]
                self.gaps["before request 2" if k == 2 else "before requests 3-5" if k < 6 else "before requests 6-20" if k < 21 else "before requests 21+"].append(gap)
        self.req_blocks[block.request] += 1

    def on_idle(self, block, now):
        self.idle[block.id] = None
        if not block.is_output:
            self.idle_by_depth[bucket(block.depth, [8, 32, 128, 512])] += 1
            if block.session is not None:
                self.last_idle[block.session] = now

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        if was_idle and not block.is_output:
            self.hit_by_depth[bucket(block.depth, [8, 32, 128, 512])] += 1
            if len(self.reuse_gap) < 200000:
                self.reuse_gap.append((now - block.idle_since) / 1000.0)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        if not block.is_output and block.idle_since is not None and len(self.evict_age) < 200000:
            self.evict_age.append((now - block.idle_since) / 1000.0)

    def select_victims(self, n, now):
        return list(islice(self.idle, n))

    def stats(self):
        per_session = Counter(self.turns.values())
        sessions = len(self.turns)
        reach = {k: sum(v for t, v in per_session.items() if t >= k) for k in range(1, 12)}
        first = [n for r, n in self.req_blocks.items() if self.req_turn.get(r) == 1]
        later = [n for r, n in self.req_blocks.items() if self.req_turn.get(r, 1) > 1]
        return {
            "sessions": sessions,
            "requests_with_new_prompt_blocks": len(self.req_blocks),
            "sessions_by_number_of_requests": {label: sum(v for t, v in per_session.items() if lo <= t <= hi)
                                               for label, lo, hi in (("1", 1, 1), ("2", 2, 2), ("3-5", 3, 5), ("6-20", 6, 20), ("21+", 21, 10 ** 9))},
            "p_session_sends_another_request_after_k": {str(k): round(reach[k + 1] / reach[k], 3) for k in range(1, 11) if reach[k]},
            "seconds_between_a_sessions_requests": {k: pcts(v) | {"n": len(v)} for k, v in sorted(self.gaps.items())},
            "new_prompt_blocks_computed_per_request": {"first_request_of_session": pcts(first), "later_requests": pcts(later)},
            "blocks_cached": dict(self.blocks),
            "share_of_idle_prompt_blocks_reused_before_eviction_by_depth": {k: round(self.hit_by_depth[k] / v, 3) for k, v in sorted(self.idle_by_depth.items())},
            "seconds_idle_before_reuse": pcts(self.reuse_gap),
            "seconds_idle_before_eviction_under_lru": pcts(self.evict_age),
        }
