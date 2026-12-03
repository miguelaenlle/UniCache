"""Task-aware retention, in the spirit of UniCache's workload-aware policy,
written fresh for this interface.

Blocks are labelled by task (the part of the session id before "/") and the
policy learns online, per task, how often an idle prompt block is reused and
how long that takes. An idle block is kept until `idle time + P(reuse) x
typical reuse gap` and the block whose deadline is earliest goes first.
Generated-token blocks go before everything (they are never reused here), and
blocks that several requests have already shared form their own class.

It uses task labels, which production traces do not carry: it is a labelled
baseline, not something an agent is given.
"""
from collections import deque

from kvpolicy.policies._heap import HeapPolicy

PRIOR_P, PRIOR_GAP_MS = 0.5, 60_000.0


class _TaskStats:
    __slots__ = ("idled", "reused", "gaps", "gap_p90", "since")

    def __init__(self):
        self.idled = 0
        self.reused = 0
        self.gaps = deque(maxlen=512)
        self.gap_p90 = PRIOR_GAP_MS
        self.since = 0

    def p_reuse(self):
        return (self.reused + PRIOR_P * 4) / (self.idled + 4)

    def add_gap(self, gap):
        self.gaps.append(gap)
        self.since += 1
        if self.since >= 32:
            self.since = 0
            ordered = sorted(self.gaps)
            self.gap_p90 = ordered[int(0.9 * (len(ordered) - 1))]


class Policy(HeapPolicy):
    def __init__(self, capacity_blocks, block_size, shared_hits=2, **params):
        super().__init__(capacity_blocks, block_size)
        self.shared_hits = shared_hits
        self.tasks = {}

    def _label(self, block):
        if block.hits >= self.shared_hits:
            return "<shared>"
        session = block.session
        return session.split("/", 1)[0] if session else "<none>"

    def _stats(self, label):
        stats = self.tasks.get(label)
        if stats is None:
            stats = self.tasks[label] = _TaskStats()
        return stats

    def on_hit(self, block, now, was_idle):
        super().on_hit(block, now, was_idle)
        if was_idle and not block.is_output:
            stats = self._stats(self._label(block))
            stats.reused += 1
            stats.add_gap(now - block.idle_since)

    def key(self, block, now):
        if block.is_output:
            return float("-inf")
        stats = self._stats(self._label(block))
        stats.idled += 1
        return now + stats.p_reuse() * stats.gap_p90

    def stats(self):
        return {label: {"p_reuse": round(s.p_reuse(), 3), "gap_p90_s": round(s.gap_p90 / 1000.0, 1), "idled": s.idled}
                for label, s in sorted(self.tasks.items())}
