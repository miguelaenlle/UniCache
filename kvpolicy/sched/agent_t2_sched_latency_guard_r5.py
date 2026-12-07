"""New sessions first, then long-running sessions, with a starvation guard.

The server is usually slot-bound (32 running), so the mean is set by who gets
the next free slot. Measured on the replay:
- A request from a session not seen before (mostly single-turn sessions)
  holds its slot for less time than a later turn, so new sessions go first,
  in arrival order.
- Among later turns, sessions with more admitted turns go first (their prefix
  is cached and recently used, so they prefill cheaply and before eviction).
- Anything that has waited GUARD_MS goes ahead of everything, oldest first.
  The guard sets the p99 time to first token (p99 ~ guard + 0.7 s).

Stats also track a "virtual FIFO": with the same admission count, when would
first come, first served have admitted each request. Its wait distribution
estimates FIFO's tail on the live traffic.
"""
from bisect import insort
from collections import deque

from kvpolicy.sched_api import SchedPolicy as Base

GUARD_MS = 14000.0


class SchedPolicy(Base):
    def __init__(self, **params):
        self.known = set()   # sessions with an admitted request
        self.turns = {}      # session -> requests admitted
        self.prev = {}       # request -> session, at last pass
        self.vq = deque()    # first_seen of requests not yet admitted under virtual FIFO
        self.vwaits = []     # sorted virtual-FIFO waits (ms)
        self.waits = []      # sorted actual admission waits (ms)
        self.first = {}      # request -> first_seen, while waiting
        self.calls = 0
        self.guarded = 0

    def order(self, waiting, running, now):
        self.calls += 1
        prev = self.prev
        turns = self.turns
        known = self.known
        # Requests gone from the queue since last pass were admitted.
        cur = {}
        for w in waiting:
            cur[w.request] = w.session
        for r, sess in prev.items():
            if r not in cur:
                if sess is not None:
                    known.add(sess)
                    turns[sess] = turns.get(sess, 0) + 1
                if self.vq:
                    insort(self.vwaits, now - self.vq.popleft())
                insort(self.waits, now - self.first.pop(r, now))
        for w in waiting:
            if w.request not in prev and w.request not in self.first:
                self.vq.append(w.first_seen)
                self.first[w.request] = w.first_seen
        self.prev = cur

        urgent = []
        rest = []
        for i, w in enumerate(waiting):
            if now - w.first_seen >= GUARD_MS:
                urgent.append((w.first_seen, i))
            elif w.session not in known:
                rest.append((0, -w.prompt_tokens, i))
            else:
                rest.append((1, -turns.get(w.session, 1), i))
        if urgent:
            self.guarded += 1
            urgent.sort()
        rest.sort()
        return [i for _, i in urgent] + [t[-1] for t in rest]

    def stats(self):
        def q(xs, p):
            return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None
        return {"calls": self.calls, "guarded_calls": self.guarded,
                "vfifo_p50": q(self.vwaits, 0.5), "vfifo_p90": q(self.vwaits, 0.9),
                "vfifo_p99": q(self.vwaits, 0.99), "vfifo_n": len(self.vwaits),
                "wait_p50": q(self.waits, 0.5), "wait_p99": q(self.waits, 0.99)}
