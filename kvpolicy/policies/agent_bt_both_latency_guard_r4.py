"""Joint policy.

Eviction: generated-token blocks first (never reused), then LRU prompt blocks.
Admission: smallest predicted cost first, where cost ~ KV-time of the request:
O * (P + O_W * O), with P the prompt length and O a predicted output length
learned online per prompt-length bucket (and per session for follow-up turns).
In this traffic short prompts generate far longer outputs than long ones.
Requests that have waited past AGE_MS go first in arrival order to protect the
tail. New admissions are held while running requests hold most of the cache,
since their outputs keep growing and would otherwise force preemptions.
"""
import math

from kvpolicy.api import Policy as Base

AGE_MS = 1_000_000.0   # requests waiting longer go first, in arrival order
PRIOR_OUT = 2000.0   # output tokens assumed before anything is observed
PRIOR_W = 4.0        # weight of the prior in each bucket's mean
SESS_W = 0.8         # weight of the session's previous output in the prediction
HOLD_FRAC = 0.9      # hold new admissions while running requests hold this share of the cache
O_W = 0.15           # cost = O * (P + O_W * O)


def _bucket(pt):
    """Half-octave bucket of a prompt length."""
    return int(2.0 * math.log2(pt + 1))


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.out_idle = {}   # idle generated-token blocks, oldest first
        self.idle = {}       # idle prompt blocks, oldest first
        self.req_info = {}   # request -> (prompt tokens, session)
        self.req_out = {}    # request -> output blocks observed so far
        self.bsum = {}       # prompt bucket -> sum of output tokens
        self.bcnt = {}       # prompt bucket -> count
        self.sess_out = {}   # session -> output tokens of its latest finished request
        self.n_aged = 0
        self.max_wait = 0.0
        self.last_sample = {}   # request -> its output sample, withdrawn if it was a preemption
        self.n_preempt = 0
        self.present = 0       # cached blocks (held or idle)
        self.n_held = 0

    # ---- cache ----
    def on_cached(self, block, now):
        self.present += 1
        if block.is_output:
            self.req_out[block.request] = block.depth

    def on_idle(self, block, now):
        if block.is_output:
            self.out_idle[block.id] = None
            r = block.request
            if self.req_out.get(r) == block.depth:
                self._finish(r, block.depth)
        else:
            self.idle[block.id] = None

    def _finish(self, r, depth):
        info = self.req_info.pop(r, None)
        self.req_out.pop(r, None)
        if info is None:
            return
        pt, sess = info
        out = depth * self.block_size - pt
        if out < 0:
            out = 0
        b = _bucket(pt)
        self.bsum[b] = self.bsum.get(b, 0.0) + out
        self.bcnt[b] = self.bcnt.get(b, 0) + 1
        # kept so the sample can be withdrawn if this was a preemption, not an end
        self.last_sample[r] = (b, out, pt, sess)
        if sess is not None:
            self.sess_out[sess] = out

    def _unfinish(self, r):
        b, out, pt, sess = self.last_sample.pop(r)
        self.bsum[b] -= out
        self.bcnt[b] -= 1
        self.req_info[r] = (pt, sess)
        self.n_preempt += 1

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def on_evicted(self, block, now):
        self.present -= 1
        self.idle.pop(block.id, None)
        self.out_idle.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for src in (self.out_idle, self.idle):
            for bid in src:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def _pred_out(self, pt, sess):
        b = _bucket(pt)
        o = (self.bsum.get(b, 0.0) + PRIOR_OUT * PRIOR_W) / (self.bcnt.get(b, 0) + PRIOR_W)
        so = self.sess_out.get(sess) if sess is not None else None
        if so is not None:
            o = (1.0 - SESS_W) * o + SESS_W * so
        return o

    def order(self, waiting, running, now):
        aged, rest = [], []
        info = self.req_info
        for i, w in enumerate(waiting):
            r = w.request
            if r not in info:
                if w.preempted and r in self.last_sample:
                    self._unfinish(r)
                else:
                    info[r] = (w.prompt_tokens, w.session)
            wait = now - w.first_seen
            if wait > self.max_wait:
                self.max_wait = wait
            if wait > AGE_MS:
                aged.append(i)
            else:
                pt = w.prompt_tokens
                o = self._pred_out(pt, w.session)
                rest.append((o * (pt + O_W * o), i))
        if aged:
            self.n_aged += 1
        # Running requests' outputs keep growing; admitting more once they hold
        # most of the cache only leads to preemptions (which drop all their KV).
        busy = self.present - len(self.idle) - len(self.out_idle)
        if busy > HOLD_FRAC * self.capacity_blocks:
            self.n_held += 1
            return aged
        rest.sort()
        return aged + [i for _, i in rest]

    def stats(self):
        return {"passes_with_aged": self.n_aged, "max_wait_ms": round(self.max_wait),
                "preemptions": self.n_preempt, "held_passes": self.n_held,
                "bucket_mean_out": {b: round(self.bsum[b] / self.bcnt[b]) for b in sorted(self.bcnt)},
                "bucket_n": {b: self.bcnt[b] for b in sorted(self.bcnt)},
                "sessions_with_history": len(self.sess_out)}
