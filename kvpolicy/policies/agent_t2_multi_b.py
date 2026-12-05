"""Evict generated-token blocks before any prompt block; otherwise LRU with a
graded recency bonus for live prompt blocks.

Output blocks are never reused (a follow-up prompt does not contain the
generated text), so they go first. A prompt block from a session that has
issued 2+ requests is ranked as if it had turned idle 60 s later; one that
has been hit at least once, 90 s later. Within a request all blocks share a
session and a time and a parent's hits are >= its child's, so a parent never
ranks below its child.
Never-hit blocks of single-request sessions get a small bonus that shrinks
with depth (shared templates sit at the start of prompts): +30 s at depth 0,
0 from depth 32. A parent's depth is smaller, so its bonus is >= its child's.
Ghost blocks (hash evicted before, then recomputed) are tracked for stats only.
The heap's seq tiebreak keeps vLLM's idle order (a request's tail before its
head).
"""
from collections import OrderedDict

from kvpolicy.policies._heap import HeapPolicy

BONUS_MS = 30000.0
SHALLOW_BONUS_MS = 30000.0
SHALLOW_SPAN = 32
EVICTED_HASH_CAP = 100000  # also the ghost list
SHORT_T1_BLOCKS = 8  # a first request caching fewer new prompt blocks often continues
CLASS_LABELS = ("hit1", "hit2p", "ghost", "t1_short", "multi_nohit", "single_nohit")

DEPTH_EDGES = (8, 32, 128, 512)
DEPTH_LABELS = ("0-7", "8-31", "32-127", "128-511", "512+")
GAP_EDGES_MS = (1000.0, 10000.0, 60000.0, 300000.0)
GAP_LABELS = ("<1s", "1-10s", "10-60s", "60-300s", "300s+")
REGAP_EDGES_MS = (10000, 30000, 60000, 120000, 300000)
REGAP_LABELS = ("<10s", "10-30s", "30-60s", "60-120s", "120-300s", "300s+")
SHALLOW_DEPTH = 16  # stats only
FIRST_PROMPT_EDGES = (8, 32, 128)
FIRST_PROMPT_LABELS = ("0-7", "8-31", "32-127", "128+")
FIRST_OUT_EDGES = (1, 4, 16)
FIRST_OUT_LABELS = ("0", "1-3", "4-15", "16+")


def _bucket(x, edges):
    for i, e in enumerate(edges):
        if x < e:
            return i
    return len(edges)


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.evicted_output = 0
        self.evicted_prompt = 0
        self.evicted_prompt_hits0 = 0
        self.evicted_prompt_hits_ge1 = 0
        self.hits_by_depth = [0] * len(DEPTH_LABELS)
        self.hits_first = 0   # block.hits == 1 after this hit
        self.hits_multi = 0   # block.hits >= 2 after this hit
        self.idle_gap = [0] * len(GAP_LABELS)
        self.sessions = set()
        self.requests = set()
        self.none_session_blocks = 0
        self.output_blocks_cached = 0
        self.prompt_blocks_cached = 0
        # hash -> (had hits, depth bucket, class, evicted at) of evicted prompt blocks, oldest first
        self.evicted_hash = OrderedDict()
        self.recomputed_hits0 = 0
        self.recomputed_hits_ge1 = 0
        self.recomputed_by_depth = [0] * len(DEPTH_LABELS)
        self.evict_age = [0] * len(GAP_LABELS)
        self.sess_reqs = {}  # session -> number of distinct requests seen
        self.sess_last = {}  # session -> last request id seen
        self.idle_class = {}  # id -> class fixed when the block turned idle
        self.evicted_by_class = dict.fromkeys(CLASS_LABELS, 0)
        self.recomputed_by_class = dict.fromkeys(CLASS_LABELS, 0)
        self.evict_age_sum = dict.fromkeys(CLASS_LABELS, 0.0)  # ms, by class
        # eviction -> recompute gap, by class
        self.recompute_gap = {c: [0] * len(REGAP_LABELS) for c in CLASS_LABELS}
        self.ghost_ids = set()  # cached prompt blocks whose hash was evicted before
        self.ghost_cached = 0
        self.ghost_hit = 0
        self.ghost_depth = [0] * len(DEPTH_LABELS)
        # first request of each session: blocks it cached, and whether any was hit
        self.first_prompt_blocks = {}
        self.first_out_blocks = {}
        self.first_shared = set()
        self.req_new_prompt = {}  # request -> prompt blocks it newly cached
        self.sess_idle_at = {}  # session -> time of its latest block release
        self.turn_gap = [0] * len(REGAP_LABELS)
        self.recomputed_same_session = dict.fromkeys(CLASS_LABELS, 0)
        self.recomputed_cross_session = dict.fromkeys(CLASS_LABELS, 0)
        self.recomputed_shallow_by_class = dict.fromkeys(CLASS_LABELS, 0)
        self.recomputed_single_by_depth = [0] * len(DEPTH_LABELS)
        self.evicted_single_by_depth = [0] * len(DEPTH_LABELS)

    def _class(self, block):
        if block.hits >= 2:
            return "hit2p"
        if block.hits == 1:
            return "hit1"
        if block.id in self.ghost_ids:
            return "ghost"
        if self._t1_short(block):
            return "t1_short"
        if self.sess_reqs.get(block.session, 0) >= 2:
            return "multi_nohit"
        return "single_nohit"

    def _t1_short(self, block):
        return (self.sess_reqs.get(block.session) == 1
                and self.req_new_prompt.get(block.request, 0) < SHORT_T1_BLOCKS)

    def key(self, block, now):
        if block.is_output:
            return (0, now)
        if block.hits >= 1:
            h = 3 * BONUS_MS
        elif self.sess_reqs.get(block.session, 0) >= 2:
            h = 2 * BONUS_MS
        else:
            h = SHALLOW_BONUS_MS * max(0.0, 1.0 - block.depth / SHALLOW_SPAN)
        return (1, now + h)

    def on_cached(self, block, now):
        super().on_cached(block, now)
        s = block.session
        if s is not None and block.request != self.sess_last.get(s):
            self.sess_last[s] = block.request
            self.sess_reqs[s] = self.sess_reqs.get(s, 0) + 1
            last = self.sess_idle_at.get(s)
            if last is not None:
                self.turn_gap[_bucket(now - last, REGAP_EDGES_MS)] += 1
        if s is not None and self.sess_reqs[s] == 1:
            d = self.first_out_blocks if block.is_output else self.first_prompt_blocks
            d[s] = d.get(s, 0) + 1
        if block.is_output:
            self.output_blocks_cached += 1
        else:
            self.prompt_blocks_cached += 1
            self.req_new_prompt[block.request] = self.req_new_prompt.get(block.request, 0) + 1
            prev = self.evicted_hash.pop(block.hash, None)
            if prev is not None:
                self.ghost_ids.add(block.id)
                self.ghost_cached += 1
                self.ghost_depth[_bucket(block.depth, DEPTH_EDGES)] += 1
                was_hit, dbin, cls, evicted_at, ev_sess = prev
                self.recompute_gap[cls][_bucket(now - evicted_at, REGAP_EDGES_MS)] += 1
                if ev_sess == block.session:
                    self.recomputed_same_session[cls] += 1
                else:
                    self.recomputed_cross_session[cls] += 1
                if block.depth < SHALLOW_DEPTH:
                    self.recomputed_shallow_by_class[cls] += 1
                if was_hit:
                    self.recomputed_hits_ge1 += 1
                else:
                    self.recomputed_hits0 += 1
                self.recomputed_by_depth[dbin] += 1
                self.recomputed_by_class[cls] += 1
                if cls == "single_nohit":
                    self.recomputed_single_by_depth[dbin] += 1
        if block.session is None:
            self.none_session_blocks += 1
        else:
            self.sessions.add(block.session)
        self.requests.add(block.request)

    def on_idle(self, block, now):
        # only blocks never held by another request mark this session's release
        if block.session is not None and block.hits == 0:
            self.sess_idle_at[block.session] = now
        super().on_idle(block, now)
        if not block.is_output:
            self.idle_class[block.id] = self._class(block)

    def on_hit(self, block, now, was_idle):
        if was_idle and block.idle_since is not None:
            self.idle_gap[_bucket(now - block.idle_since, GAP_EDGES_MS)] += 1
        super().on_hit(block, now, was_idle)
        self.idle_class.pop(block.id, None)
        if block.session is not None and self.sess_reqs.get(block.session) == 1:
            self.first_shared.add(block.session)
        self.hits_by_depth[_bucket(block.depth, DEPTH_EDGES)] += 1
        if block.hits >= 2:
            self.hits_multi += 1
        else:
            self.hits_first += 1
            if block.hits == 1 and block.id in self.ghost_ids:
                self.ghost_hit += 1

    def on_evicted(self, block, now):
        super().on_evicted(block, now)
        cls = self.idle_class.pop(block.id, None)
        if block.is_output:
            self.evicted_output += 1
        else:
            self.evicted_prompt += 1
            if cls is None:
                cls = self._class(block)
            self.evicted_by_class[cls] += 1
            dbin = _bucket(block.depth, DEPTH_EDGES)
            if cls == "single_nohit":
                self.evicted_single_by_depth[dbin] += 1
            eh = self.evicted_hash
            eh[block.hash] = (block.hits > 0, dbin, cls, now, block.session)
            eh.move_to_end(block.hash)
            if len(eh) > EVICTED_HASH_CAP:
                eh.popitem(last=False)
            if block.idle_since is not None:
                self.evict_age[_bucket(now - block.idle_since, GAP_EDGES_MS)] += 1
                self.evict_age_sum[cls] += now - block.idle_since
            if block.hits:
                self.evicted_prompt_hits_ge1 += 1
            else:
                self.evicted_prompt_hits0 += 1
        self.ghost_ids.discard(block.id)

    def _first_hist(self, counts, edges, labels):
        out = {"multi": [0] * len(labels), "single": [0] * len(labels)}
        for s, n in self.sess_reqs.items():
            split = "multi" if n >= 2 else "single"
            out[split][_bucket(counts.get(s, 0), edges)] += 1
        return {k: dict(zip(labels, v)) for k, v in out.items()}

    def stats(self):
        shared = {"multi": 0, "single": 0}
        for s in self.first_shared:
            shared["multi" if self.sess_reqs.get(s, 0) >= 2 else "single"] += 1
        return {
            "first_prompt_hist": self._first_hist(
                self.first_prompt_blocks, FIRST_PROMPT_EDGES, FIRST_PROMPT_LABELS),
            "first_out_hist": self._first_hist(
                self.first_out_blocks, FIRST_OUT_EDGES, FIRST_OUT_LABELS),
            "first_shared": shared,
            "evicted_output": self.evicted_output,
            "evicted_prompt": self.evicted_prompt,
            "evicted_prompt_hits0": self.evicted_prompt_hits0,
            "evicted_prompt_hitsGE1": self.evicted_prompt_hits_ge1,
            "hits_by_depth": dict(zip(DEPTH_LABELS, self.hits_by_depth)),
            "hits_first": self.hits_first,
            "hits_multi": self.hits_multi,
            "idle_gap_hist": dict(zip(GAP_LABELS, self.idle_gap)),
            "sessions_seen": len(self.sessions),
            "requests_seen": len(self.requests),
            "none_session_blocks": self.none_session_blocks,
            "output_blocks_cached": self.output_blocks_cached,
            "prompt_blocks_cached": self.prompt_blocks_cached,
            "recomputed_hits0": self.recomputed_hits0,
            "recomputed_hitsGE1": self.recomputed_hits_ge1,
            "recomputed_by_depth": dict(zip(DEPTH_LABELS, self.recomputed_by_depth)),
            "evict_age_hist": dict(zip(GAP_LABELS, self.evict_age)),
            "sessions_multi": sum(1 for c in self.sess_reqs.values() if c >= 2),
            "sessions_ge3": sum(1 for c in self.sess_reqs.values() if c >= 3),
            "evicted_by_class": dict(self.evicted_by_class),
            "recomputed_by_class": dict(self.recomputed_by_class),
            "evict_age_mean_s_by_class": {
                c: round(self.evict_age_sum[c] / self.evicted_by_class[c] / 1000.0, 2)
                if self.evicted_by_class[c] else None
                for c in CLASS_LABELS
            },
            "recompute_gap_by_class": {
                c: dict(zip(REGAP_LABELS, self.recompute_gap[c])) for c in CLASS_LABELS
            },
            "turn_gap_hist": dict(zip(REGAP_LABELS, self.turn_gap)),
            "recomputed_same_session": dict(self.recomputed_same_session),
            "recomputed_cross_session": dict(self.recomputed_cross_session),
            "recomputed_shallow_by_class": dict(self.recomputed_shallow_by_class),
            "recomputed_single_by_depth": dict(zip(DEPTH_LABELS, self.recomputed_single_by_depth)),
            "evicted_single_by_depth": dict(zip(DEPTH_LABELS, self.evicted_single_by_depth)),
            "ghost_cached": self.ghost_cached,
            "ghost_hit": self.ghost_hit,
            "ghost_depth": dict(zip(DEPTH_LABELS, self.ghost_depth)),
        }
