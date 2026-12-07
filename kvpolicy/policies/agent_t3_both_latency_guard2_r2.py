"""Joint policy.

Eviction: generated-token blocks first (never reused), then prompt blocks of
sessions nobody is waiting on (LRU: a request's tail before its head), and
last the blocks of sessions that have a request in the queue.

Admission: prompt length does not predict output length here, but a
session's previous output does. Requests are ordered by predicted output
(previous turn's output for follow-ups, the running mean otherwise) minus a
credit for time waited, so the tail does not grow.
"""
from collections import defaultdict

from kvpolicy.api import Policy as Base


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out = {}        # idle output blocks
        self.idle = {}       # idle prompt blocks, insertion-ordered (LRU)
        self.waiting_sessions = set()
        self.outn = defaultdict(int)     # request -> output blocks cached
        self.req_sess = {}               # request -> session (for finished-output bookkeeping)
        self.sess_out = {}               # session -> output blocks of its latest finished turn
        self.sess_hist = {}              # session -> (output blocks, finished turns)
        self.follow_scale = params.get("follow_scale", 4.0)  # follow-ups also hit the cache
        self.turn_out = [[0, 0] for _ in range(6)]  # turn index -> [output blocks, requests]
        self.tot_out = 0
        self.n_done = 0
        self.aging = params.get("aging", 0.0005)   # output blocks of credit per ms waited
        self.deadline = params.get("deadline", 13000.0)  # ms waited before FCFS takes over
        self.n_protected_evict = 0
        self.run_hist = [0] * 9
        self.wait_tokens_when_free = []

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.outn[block.request] += 1

    def on_idle(self, block, now):
        if block.is_output:
            self.out[block.id] = block
        else:
            self.idle[block.id] = block
            # a prompt block turning idle means its request has finished
            r = block.request
            s = self.req_sess.pop(r, None)
            if s is not None:
                o = self.outn.pop(r, 0)
                t, k = self.sess_hist.get(s, (0, 0))
                tm = self.turn_out[min(k, 5)]
                tm[0] += o
                tm[1] += 1
                self.sess_hist[s] = (t + o, k + 1)
                self.sess_out[s] = o * self.follow_scale
                self.tot_out += o
                self.n_done += 1

    def _drop(self, bid):
        if self.out.pop(bid, None) is None:
            self.idle.pop(bid, None)

    def on_hit(self, block, now, was_idle):
        self._drop(block.id)

    def on_evicted(self, block, now):
        self._drop(block.id)

    def select_victims(self, n, now):
        victims = []
        for bid in self.out:
            if len(victims) >= n:
                return victims
            victims.append(bid)
        ws = self.waiting_sessions
        protected = []
        for bid, b in self.idle.items():
            if len(victims) >= n:
                break
            if b.session is not None and b.session in ws:
                protected.append(bid)
            else:
                victims.append(bid)
        if len(victims) < n:
            k = n - len(victims)
            self.n_protected_evict += min(k, len(protected))
            victims.extend(protected[:k])
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        ws = set()
        rs = self.req_sess
        for w in waiting:
            if w.session is not None:
                ws.add(w.session)
                rs[w.request] = w.session
        self.waiting_sessions = ws
        if waiting:
            self.run_hist[min(running // 4, 8)] += 1
            if running < 32:
                self.wait_tokens_when_free.append(sum(w.prompt_tokens for w in waiting))
        if len(waiting) <= 1:
            return list(range(len(waiting)))
        mean = self.tot_out / self.n_done if self.n_done else 15.0
        so = self.sess_out
        aging = self.aging
        keys = []
        deadline = self.deadline
        for i, w in enumerate(waiting):
            waited = now - w.first_seen
            if waited > deadline:
                keys.append((-1e9 - waited, i))   # overdue: oldest first
                continue
            pred = so.get(w.session, mean) if w.session is not None else mean
            keys.append((pred - aging * waited, i))
        keys.sort()
        return [i for _, i in keys]

    def stats(self):
        return {"protected_evictions": self.n_protected_evict, "done": self.n_done,
                "mean_out_blocks": round(self.tot_out / max(self.n_done, 1), 2),
                "sessions_with_history": len(self.sess_out), "turn_out": self.turn_out,"run_hist": self.run_hist,
                "free_slot_passes": len(self.wait_tokens_when_free),
                "free_slot_wait_tokens_mean": round(sum(self.wait_tokens_when_free) / max(1, len(self.wait_tokens_when_free)))}
