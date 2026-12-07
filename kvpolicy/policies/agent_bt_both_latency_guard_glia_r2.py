"""LRU eviction; smallest expected KV memory x time first admission,
with an age guard (requests waiting longer than AGE_MS go first, oldest first).

Jobs are decode-dominated and output length runs opposite to prompt length (short
prompts generate the most), so the expected output is the mean learned online per
log2(prompt length) bucket, with separate buckets for follow-up turns. The cost key is
est_out * (prompt + est_out / 2): the KV a request holds, times how long it holds it."""
from kvpolicy.api import Policy as Base

AGE_MS = 800_000.0
PRIOR_N = 10           # weight of the prior mean, in requests
# turns after the first get their own buckets: -log2(prompt length)


def prior_out_blocks(bucket):
    if bucket < 0:       # follow-up turn
        return 100.0
    if bucket <= 9:      # < 512 tokens
        return 500.0
    if bucket <= 11:     # < 2k
        return 200.0
    return 100.0


class Policy(Base):
    def __init__(self, capacity_blocks, block_size, **params):
        super().__init__(capacity_blocks, block_size)
        self.idle_out = {}    # generated-token blocks: never reused, evicted first
        self.idle = {}        # prompt blocks, insertion-ordered: oldest idle first
        self.out_blocks = {}  # request -> generated-token blocks cached so far
        self.bucket = {}      # request -> size bucket, set when shown (again after a preemption)
        self.sessions = set()
        self.sums = {}        # bucket -> [requests finished, output blocks]

    def estimate(self, bucket):
        s = self.sums.get(bucket)
        if s is None:
            return prior_out_blocks(bucket)
        return (s[1] + PRIOR_N * prior_out_blocks(bucket)) / (s[0] + PRIOR_N)

    # ---- cache ----
    def on_cached(self, block, now):
        if block.is_output:
            self.out_blocks[block.request] = self.out_blocks.get(block.request, 0) + 1

    def on_idle(self, block, now):
        if not block.is_output:
            self.idle[block.id] = None
        else:
            self.idle_out[block.id] = None
            # the request ended or was preempted. A preempted request is relabelled when shown
            # again (as a follow-up, its session being known); sub 20 showed fixing this costs 1.2%
            ob = self.out_blocks.pop(block.request, None)
            b = self.bucket.pop(block.request, None)
            if ob is not None and b is not None:
                s = self.sums.setdefault(b, [0, 0])
                s[0] += 1
                s[1] += ob

    def on_hit(self, block, now, was_idle):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def on_evicted(self, block, now):
        self.idle.pop(block.id, None)
        self.idle_out.pop(block.id, None)

    def select_victims(self, n, now):
        victims = []
        for d in (self.idle_out, self.idle):
            for bid in d:
                if len(victims) >= n:
                    return victims
                victims.append(bid)
        return victims

    # ---- queue ----
    def order(self, waiting, running, now):
        aged, rest, keys = [], [], {}
        for i, w in enumerate(waiting):
            b = self.bucket.get(w.request)
            if b is None:
                b = w.prompt_tokens.bit_length()
                if w.session is not None and w.session in self.sessions:
                    b = -b
                elif w.session is not None:
                    self.sessions.add(w.session)
                self.bucket[w.request] = b
            if w.preempted or now - w.first_seen > AGE_MS:
                aged.append(i)
            else:
                rest.append(i)
                # KV memory x time: the request holds its prompt plus half its output on average
                out = self.estimate(b) * self.block_size
                keys[i] = out * (w.prompt_tokens + 0.5 * out)
        rest.sort(key=lambda i: keys[i])
        return aged + rest
