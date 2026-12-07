"""Joint policy: output blocks evicted first, then prompt blocks least recently
used; admission shortest predicted output first, with aging."""
from itertools import islice
from collections import defaultdict

from kvpolicy.api import Policy as Base

BLEND = 0.5        # weight of the previous turn's output length
BLOCK_MS = 320.0     # initial decode time of one output block (16 tokens x 20 ms);
                     # then measured online from output-block cache events
ALPHA = 0.3          # weight of time waited against predicted decode time


def _bucket(t):
    for b in (256, 512, 1024, 2048):
        if t < b:
            return b
    return 4096


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}     # idle output blocks, oldest first
        self.idle_prompt = {}  # idle prompt blocks, oldest first
        self.req_sess = {}
        self.sess_reqs = defaultdict(list)   # session -> requests, arrival order
        self.outblk = defaultdict(int)
        self.pred = {}               # request -> predicted output blocks
        self.finished = set()        # requests seen ending, not yet learned
        self.done = set()
        self.mean_first = [0, 0]     # [count, sum of output blocks]
        self.mean_follow = [0, 0]
        self.first_by_len = defaultdict(lambda: [0, 0])  # prompt bucket -> [n, sum]
        self.plen = {}
        self.blk_ms = BLOCK_MS       # measured decode time per output block (mean)
        self.gap_n = 0
        self.gap_sum = 0.0
        self.last_out_t = {}         # request -> time its last output block was cached

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            r = block.request
            self.outblk[r] += 1
            # time between a request's consecutive output blocks = decode time per block
            t = self.last_out_t.get(r)
            if t is not None and now > t:
                self.gap_n += 1
                self.gap_sum += now - t
                self.blk_ms = (self.gap_sum + 20 * BLOCK_MS) / (self.gap_n + 20)
            self.last_out_t[r] = now

    def on_idle(self, block, now):
        self.finished.add(block.request)  # its own blocks idle: request ended
        if block.is_output:
            self.idle_out[block.id] = None
        else:
            self.idle_prompt[block.id] = None

    def on_hit(self, block, now, was_idle):
        self.idle_prompt.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle_prompt.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        v = list(islice(self.idle_out, n))
        if len(v) < n:
            v += list(islice(self.idle_prompt, n - len(v)))
        return v

    # ---- queue ----
    def order(self, waiting, running, now):
        rest = []
        for i, w in enumerate(waiting):
            r = w.request
            if r not in self.req_sess:
                self.req_sess[r] = w.session
                self.plen[r] = w.prompt_tokens
                reqs = self.sess_reqs[w.session]
                self.pred[r] = self.predict(reqs, w.prompt_tokens)
                reqs.append(r)
            # predicted decode time minus time already waited
            rest.append((self.pred[r] * self.blk_ms - ALPHA * (now - w.first_seen), i))
        rest.sort()
        return [i for _, i in rest]

    def predict(self, prev_reqs, prompt_tokens):
        """Expected output blocks: online mean for first/follow-up turns,
        blended with the session's previous output for follow-ups."""
        self.learn()
        if not prev_reqs:
            n, s = self.mean_first
            m = s / n if n else 16.0
            nb, sb = self.first_by_len[_bucket(prompt_tokens)]
            # shrink the bucket mean toward the overall mean when it is thin
            return (sb + 20 * m) / (nb + 20)
        n, s = self.mean_follow
        m = s / n if n else 16.0
        last = prev_reqs[-1]
        if last not in self.done:
            return m
        return BLEND * self.outblk[last] + (1 - BLEND) * m

    def learn(self):
        """Fold finished requests (seen turning idle) into the online means."""
        for r in self.finished:
            if r in self.done or r not in self.req_sess:
                continue
            self.done.add(r)
            self.last_out_t.pop(r, None)
            reqs = self.sess_reqs[self.req_sess[r]]
            first = reqs[0] == r
            acc = self.mean_first if first else self.mean_follow
            o = self.outblk.get(r, 0)
            acc[0] += 1
            acc[1] += o
            if first:
                b = self.first_by_len[_bucket(self.plen[r])]
                b[0] += 1
                b[1] += o
        self.finished.clear()

    def stats(self):
        return {"mean_first": self.mean_first, "mean_follow": self.mean_follow}
